"""Stage 341: pairs of autoencoders on stage 332's scenes. The encoder, starting weights, scenes, batches and optimizer are train332.py's. Rules: NOTES.md.

    python train341.py --set disc10 --seeds 1-10 --out <folder> [--steps 50000] [--device cuda] [--units 64] [--quarter]

Writes the same files as train332.py: run.npz (codes: read x run x look x scene x unit; losses), run.json, state.pt.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage332"))
import scenes332 as S  # noqa: E402
import train332 as T  # noqa: E402

EDGE = S.SIDE // 16


def one_decoder(units):
    """The mirror of train332.one_network."""
    layers = [nn.Linear(units, 64 * EDGE ** 2)]
    for a, b in ((64, 64), (64, 32), (32, 16), (16, 1)):
        layers += [nn.GELU(), nn.ConvTranspose2d(a, b, 4, stride=2, padding=1)]
    return nn.Sequential(*layers)


class Autoencoders(T.Networks):
    """train332's encoders, then one decoder each (both looks of a run start from the same decoder too)."""

    def __init__(self, seeds, units):
        super().__init__(seeds, units)
        made = []
        for seed in seeds:
            torch.manual_seed(seed)
            T.one_network(units)   # the decoder's weights are drawn after the encoder's
            made += [[p.detach().clone() for p in one_decoder(units).parameters()]] * 2
        self.encoder_count = len(self.weights)
        self.weights.extend(nn.Parameter(torch.stack(same)) for same in zip(*made))

    def forward(self, x):   # the codes, as train332's networks give them
        runs, _, scenes = x.shape[:3]
        *layers, weight, bias = list(self.weights)[:self.encoder_count]
        x = x.flatten(0, 1).transpose(0, 1)
        for w, b in zip(layers[::2], layers[1::2]):
            x = F.gelu(F.conv2d(x, w.flatten(0, 1), b.flatten(), stride=2, padding=1, groups=2 * runs))
        x = x.reshape(scenes, 2 * runs, -1).transpose(0, 1)
        return torch.baddbmm(bias[:, None], x, weight.transpose(1, 2)).unflatten(0, (runs, 2))

    def rebuild(self, codes):   # run x look x scene x unit -> run x look x scene x 64 x 64
        runs, _, scenes = codes.shape[:3]
        weight, bias, *layers = list(self.weights)[self.encoder_count:]
        x = torch.baddbmm(bias[:, None], codes.flatten(0, 1), weight.transpose(1, 2))
        x = x.transpose(0, 1).reshape(scenes, 2 * runs * 64, EDGE, EDGE)
        for w, b in zip(layers[::2], layers[1::2]):
            x = F.conv_transpose2d(F.gelu(x), w.flatten(0, 1), b.flatten(), stride=2, padding=1, groups=2 * runs)
        return x.transpose(0, 1).unflatten(0, (runs, 2))


def rebuild_loss(made, wanted):
    """One number a run: the mean squared error over looks, scenes and pixels."""
    return (made - wanted).square().mean((1, 2, 3, 4))


def scale(name, device, cut=lambda x: x):
    """The average picture of each look and the overall SD around it, from 2,000 scenes used for nothing else."""
    x = cut(S.scenes("calibrate", 341, 0, 2000, S.SETS[name])["pictures"])
    middle = x.mean(0)
    return middle[None, :, None].to(device), float((x - middle).square().mean().sqrt())


def train(name, seeds, steps, out, device="cpu", units=T.UNITS, quarter=False):
    assert steps % T.EVERY == 0, "whole pools only"
    out.mkdir(parents=True, exist_ok=True)
    what = dict(set=name, goal="rebuild", batches="random", seeds=list(seeds), quarter=quarter, **({} if units == T.UNITS else dict(units=units)))
    cut = S.quarter if quarter else (lambda x: x)
    net = Autoencoders(seeds, units).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=T.RATE)
    held = S.held_out(name)
    test = cut(held["pictures"]).transpose(0, 1).to(device)
    middle, spread = scale(name, device, cut)
    done, spent, reads, losses = 0, 0., {}, []
    if (out / "state.pt").exists():
        state = torch.load(out / "state.pt", map_location=device, weights_only=False)
        assert state["what"] == what, (state["what"], what)
        net.load_state_dict(state["net"]); optimizer.load_state_dict(state["optimizer"])
        done, spent, reads, losses = state["done"], state["spent"], state["reads"], state["losses"]
    else:
        reads[0] = T.encode(net, test).cpu().numpy()

    start, recent, run = time.time(), 0, torch.arange(len(seeds), device=device)[:, None]
    for step in range(done + 1, steps + 1):
        k = (step - 1) % T.EVERY
        if k == 0:
            pool = (step - 1) // T.EVERY
            x = torch.stack([cut(S.scenes("train", seed, pool, T.POOL, S.SETS[name], device)["pictures"]) for seed in seeds])
            chosen = torch.as_tensor(np.stack([T.pick(np.random.default_rng([332, 9, seed, pool])) for seed in seeds]), device=device)
        batch = x[run, chosen[:, k]].transpose(1, 2)
        loss = rebuild_loss(net.rebuild(net(batch)), (batch - middle) / spread)
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        net.clip()
        optimizer.step()
        recent = recent + loss.detach()
        if step % T.MEAN == 0:
            losses.append((recent / T.MEAN).cpu().numpy()); recent = 0
        if step in T.READS:
            reads[step] = T.encode(net, test).cpu().numpy()
        if step % T.KEEP == 0 or step == steps:
            now = spent + time.time() - start
            assert np.isfinite(losses).all()
            state = dict(what=what, net=net.state_dict(), optimizer=optimizer.state_dict(), done=step, spent=now, reads=reads, losses=losses)
            T.replace(out / "state.pt", lambda f: torch.save(state, f))
            print(f"{out.name} step {step}, {now:.0f} s, loss " + " ".join(f"{v:.4f}" for v in losses[-1]) + " (at first: " + " ".join(f"{v:.2f}" for v in losses[0]) + ")", flush=True)
    order = sorted(reads)
    T.replace(out / "run.npz", lambda f: np.savez(f, steps=np.array(order), codes=np.stack([reads[s] for s in order]), losses=np.stack(losses, 1).astype(np.float32)))
    files = {"train341.py": HERE / "train341.py", "train332.py": Path(T.__file__), "scenes332.py": Path(S.__file__)}
    about = dict(what, steps=steps, seconds=round(spent + time.time() - start, 1), device=str(device), machine=platform.machine(), torch=torch.__version__, held_out=held["sha"],
                 code={n: hashlib.sha256(f.read_bytes()).hexdigest()[:12] for n, f in files.items()})
    T.replace(out / "run.json", lambda f: f.write_text(json.dumps(about, indent=1)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=S.SETS, required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--units", type=int, default=T.UNITS)
    p.add_argument("--quarter", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    first, _, last = a.seeds.partition("-")
    train(a.set, range(int(first), int(last or first) + 1), a.steps, a.out, a.device, a.units, a.quarter)
