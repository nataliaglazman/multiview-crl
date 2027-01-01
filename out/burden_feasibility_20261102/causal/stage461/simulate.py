"""CPU study with training-only local principal components from the fixed simulated bank."""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "simulation"
BANK = ROOT.parents[1] / "bank_causal_nofield_fixedpos_s302a"
SEEDS = (42, 1, 2)
ARMS = ["C", "A", "Lwithin", "Lcross"] + [
    f"{main}{local}{ratio}"
    for main in ("C", "A")
    for local in ("within", "cross")
    for ratio in (1, 13)
]
STEPS = 1500
torch.set_num_threads(1)


def patches(scan, split, size):
    x = np.load(BANK / f"{split}_{scan}.npy", mmap_mode="r")
    assert x.shape == (size, 64, 64, 64)
    avg = np.empty((size, 16, 16, 16), np.float32)
    for i in range(0, size, 40):
        a = x[i : i + 40].astype(np.float32)
        avg[i : i + 40] = a.reshape(-1, 16, 4, 16, 4, 16, 4).mean((2, 4, 6))
    cubes = avg.reshape(size, 4, 4, 4, 4, 4, 4).transpose(0, 1, 3, 5, 2, 4, 6)
    return cubes.reshape(size, 64, 64).transpose(1, 0, 2).astype(float)


def inputs(scan):
    x, y = patches(scan, "train", 2000), patches(scan, "test", 1000)
    m = x.mean(1, keepdims=True)
    x, y = x - m, y - m
    _, v = np.linalg.eigh(x.transpose(0, 2, 1) @ x)
    basis = v[:, :, -8:]
    s = (x @ basis).std(1, keepdims=True)
    return (np.concatenate([x, y], 1) @ basis / np.maximum(s, 1e-7)).transpose(1, 0, 2)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(8, 16), nn.GELU())
        self.code = nn.Linear(64 * 16, 64)
        self.decoder = nn.Linear(64, 64 * 8)
        self.ask = nn.Linear(64, 64 * 8)
        self.answer = nn.Parameter(torch.randn(64, 16, 8) / 4)


def standard(x):
    return (x - x.mean(-2, keepdim=True)) / (x.var(-2, keepdim=True, unbiased=False) + 1e-5).sqrt()


def logits(a, b):
    left, right = [F.normalize(standard(z), dim=-1) for z in (a, b)]
    return (left @ right.transpose(-1, -2)) / 0.1


def perturb(x):
    return F.dropout(x, p=0.15) + 0.10 * torch.randn_like(x)


def run(job):
    seed, arm = job
    x = torch.from_numpy(np.load(OUT / "features.npy"))
    assert x.shape == (2, 3000, 64, 8)
    torch.manual_seed(seed)
    nets = nn.ModuleList([Encoder(), Encoder()])
    opt = torch.optim.Adam(nets.parameters(), lr=0.001)
    main, cross = arm[0], "cross" in arm
    ratio = 13 if arm.endswith("13") else 1
    label = torch.arange(32)
    audit = hashlib.sha256()
    for p in nets.parameters():
        audit.update(p.detach().numpy().tobytes())
    history = []
    for step in range(STEPS):
        batch = torch.randperm(2000)[:32]
        clean = x[:, batch]
        first, second = perturb(clean), perturb(clean)
        if step in (0, STEPS - 1):
            audit.update(batch.numpy().tobytes() + first.numpy().tobytes() + second.numpy().tobytes())
        z = torch.stack([n.code(n.local(a).flatten(1)) for n, a in zip(nets, first)])
        if main == "C":
            sim = logits(z[0], z[1])
            base = (F.cross_entropy(sim, label) + F.cross_entropy(sim.T, label)) / 2
        elif main == "A":
            pred = torch.stack([n.decoder(a) for n, a in zip(nets, z)])
            base = F.mse_loss(pred, clean.flatten(2))
        if len(arm) > 1:
            ask = torch.cat([n.ask(a).reshape(32, 64, 8).transpose(0, 1)
                             for n, a in zip(nets, standard(z))])
            answers = [n.local(a).transpose(0, 1) @ n.answer for n, a in zip(nets, second)]
            sim = logits(ask, torch.cat(answers[::-1] if cross else answers))
            local = F.cross_entropy(sim.flatten(0, 1), label.repeat(128))
            if main == "L":
                total = local
            else:
                g, h = [torch.autograd.grad(term, z, retain_graph=True)[0] for term in (base, local)]
                weight = ratio * g.norm() / h.norm().clamp_min(1e-12)
                total = base + weight * local
                if step % 25 == 0:
                    history.append([float(weight * h.norm() / g.norm()), float(weight),
                                    float(F.cosine_similarity(g.flatten(), h.flatten(), dim=0))])
        else:
            total = base
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    with torch.no_grad():
        features = np.stack([n.code(n.local(a).flatten(1)).numpy() for n, a in zip(nets, x[:, 2000:])])
    assert np.isfinite(features).all() and features.std(1).min() > 1e-5
    if history:
        np.testing.assert_allclose(np.array(history)[:, 0], ratio, rtol=1e-5)
    np.save(OUT / f"{arm}_{seed}.npy", features)
    return dict(arm=arm, seed=seed, audit=audit.hexdigest(), history=history)


def main():
    OUT.mkdir(exist_ok=True)
    data = np.stack([inputs(scan) for scan in ("t1_04", "flair")]).astype("float32")
    assert np.isfinite(data).all()
    print("Training features", data.shape, "nonconstant counts by view", (data[:, :2000].std(1) > 1e-5).sum((1, 2)), flush=True)
    np.save(OUT / "features.npy", data)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        jobs = [(s, a) for s in SEEDS for a in ARMS]
        results = []
        for row in pool.map(run, jobs):
            print(row["arm"], row["seed"], row["audit"][:12], flush=True)
            results.append(row)
    for seed in SEEDS:
        assert len({r["audit"] for r in results if r["seed"] == seed}) == 1
    (OUT / "runs.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
