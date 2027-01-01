"""Stage 372. Label-free part. Only the saved models and image channels are read."""
import argparse
import hashlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
ROOT = D.parents[1]
BANK = D / "bank_causal_nofield_fixedpos"
STEM = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1"
GROUPS = {"recipe": "", "aninfonce": "_aninfonce", "euc": "_euc"}
N, CAL = 1000, 512
KEYS = ("t1_04", "flair")


def runs():
    for group, tag in GROUPS.items():
        for seed in ([42, 2, 3, 4, 5] if group == "recipe" else []) + list(range(6, 16)):
            suffix = "" if seed == 42 else f"_s{seed}" if seed < 6 else f"_a100_s{seed}"
            yield f"{group}_{seed}", D / "runs" / f"{STEM}{tag}_c8_20k{suffix}"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_volume(gram, code=None):
    """Row Gram of standardized-output derivatives. For directions use a tangent basis."""
    gram = gram.double()
    if code is not None:
        radius = torch.linalg.vector_norm(code.double(), dim=-1, keepdim=True)
        u = code.double() / radius
        # Householder reflection sends u to +/- the first axis. Remaining rows are tangent.
        v = u.clone()
        v[:, 0] += torch.where(u[:, 0] >= 0, 1., -1.)
        v = torch.nn.functional.normalize(v, dim=1)
        basis = (torch.eye(u.shape[1], device=u.device, dtype=u.dtype)[None, 1:]
                 - 2 * v[:, 1:, None] * v[:, None, :]) / radius[:, None]
        gram = basis @ gram @ basis.mT
    eig = torch.linalg.eigvalsh(gram)
    return torch.log2(eig).sum(-1) / 2, eig[:, 0] / eig[:, -1]


def self_test():
    torch.manual_seed(372)
    j = torch.randn(6, 8, 25, dtype=torch.double)
    z = torch.randn(6, 8, dtype=torch.double)
    gram = j @ j.mT
    lv, _ = log_volume(gram, z)
    actual = []
    for x, deriv in zip(z, j):
        def direct(dx):
            return torch.nn.functional.normalize(x + deriv @ dx, dim=0)
        jac = torch.autograd.functional.jacobian(direct, torch.zeros(25, dtype=x.dtype))
        actual.append(torch.linalg.svdvals(jac)[:7].log2().sum())
    torch.testing.assert_close(lv, torch.stack(actual), atol=1e-10, rtol=0)
    torch.testing.assert_close(log_volume(gram)[0], torch.linalg.svdvals(j).log2().sum(-1))
    torch.testing.assert_close(log_volume(9 * gram, 3 * z)[0], lv)
    # The known m-turn map of the preceding theory note.
    for m in (1, 2, 4):
        def wrap(x):
            r = (-2 * x[0].log()).sqrt()
            t = 2 * math.pi * m * x[1]
            return torch.special.ndtr(r * torch.stack([t.cos(), t.sin()]))
        a = torch.autograd.functional.jacobian(wrap, torch.tensor([.51, .17], dtype=torch.double))
        assert abs(log_volume((a @ a.T)[None])[0].item() - math.log2(m)) < 1e-9
    print("Known map, scale invariance and direct derivative checks passed.", flush=True)


def scans(split, key, n, device):
    raw, res = [np.load(BANK / f"{split}_{key}{suffix}.npy", mmap_mode="r") for suffix in ("", "_res")]
    assert n <= len(raw) == len(res)
    return torch.from_numpy(np.stack([raw[:n], res[:n]], axis=1)).to(device)


class Residual:
    """Repeat residual_bank.py at fixed masks, treating storage rounding as identity."""
    def __init__(self, key, mask, train):
        self.index = mask.flatten().nonzero().flatten()
        with np.load(BANK / f"basis_{key}.npz") as data:
            self.mean = torch.tensor(data["mean"], device=train.device)
            self.basis = torch.tensor(data["basis"][:, :16], device=train.device)
        self.scale = torch.cat([self.remove(x.float().flatten(1)) for x in train[:200, 0].split(20)]).std(correction=0)

    def remove(self, x):
        brain = (x != 0)
        n = brain.sum(1, keepdim=True)
        mu = (x * brain).sum(1, keepdim=True) / n
        sd = (((x - mu).square() * brain).sum(1, keepdim=True) / n).sqrt()
        delta = (x.index_select(1, self.index) - mu) / sd - self.mean
        return delta - (delta @ self.basis) @ self.basis.T

    def input(self, batch):
        raw = batch[:, 0].flatten(1).detach().requires_grad_()
        residual = self.remove(raw) / self.scale
        stored = batch[:, 1].flatten(1)
        err = (residual.detach() - stored.index_select(1, self.index)).abs().amax()
        # Preserve the exact forward pass while propagating derivatives through preprocessing.
        linked = stored.index_add(1, self.index, residual - residual.detach())
        return raw, torch.stack([raw, linked], 1).reshape_as(batch), err


def derivative(encode, batch, proc, mean, sd, directions):
    raw, x, err = proc.input(batch)
    out = encode(x)
    z = (out - mean) / sd
    # Evaluation mode. Each output row depends only on the corresponding scan.
    rows, channels = [], []
    for k in range(8):
        dr, dx = torch.autograd.grad(z[:, k].sum(), (raw, x), retain_graph=k < 7)
        rows.append(dr * (raw != 0))
        channels.append(dx.flatten(1))
    jac = torch.stack(rows, 1)
    dual = torch.stack(channels, 1)
    z = z.detach()
    g = jac @ jac.mT
    projected = (jac.flatten(0, 1) @ directions.T).view(len(batch), 8, -1)
    metrics = [log_volume(g, z), log_volume(g), log_volume(dual @ dual.mT, z),
               log_volume(projected @ projected.mT, z)]
    return (out.detach(), z, torch.stack([s for s, _ in metrics], 1),
            torch.stack([ratio for _, ratio in metrics], 1), err)


def run_view(model, pool, view, data, batch_size):
    train, test, proc, directions = data

    def encode(x):
        h = model._encode(x, 1, view)
        return pool.head(pool.pooled_view(h, view))[:, :8]

    with torch.no_grad():
        codes = torch.cat([encode(x.float()) for x in train.split(batch_size)])
        sd, mean = torch.std_mean(codes, dim=0)
        sd += 1e-6
    batches = [derivative(encode, x.float(), proc, mean, sd, directions) for x in test.split(batch_size)]
    out, z, metrics, ratios = [torch.cat(p).cpu().numpy() for p in list(zip(*batches))[:4]]
    err = torch.stack([p[-1] for p in batches]).max().item()
    if (not np.isfinite(metrics).all() or ratios.min() <= 0 or not err < .05):
        raise RuntimeError(f"Check spectrum or residual preprocessing, max discrepancy {err}")
    return out, z, metrics, ratios, err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    self_test()
    if args.test:
        return
    os.chdir(ROOT)
    sys.path[:0] = [str(D), str(ROOT)]
    import code_audit
    import warm

    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    outdir = HERE / "blind"
    outdir.mkdir(exist_ok=True)
    print("Scoring", len(list(runs())), "models on", device, torch.__version__, flush=True)
    # Load once, including the training mask used by every checkpoint.
    cells = warm.interior_cells(BANK)
    warm.interior_cells = lambda root: cells
    data = []
    images = np.load(BANK / "train_flair.npy", mmap_mode="r")
    mask = torch.as_tensor((images[:200] != 0).mean(0) >= .5, device=device)
    for key in KEYS:
        train = scans("train", key, CAL, device)
        test = scans("test", key, N, device)
        proc = Residual(key, mask, train)
        directions = train[:, 0].float().flatten(1)
        directions.sub_(directions.mean(0)).div_(math.sqrt(CAL - 1))
        data.append((train, test, proc, directions))
    for name, folder in runs():
        start = time.monotonic()
        dest = outdir / f"{name}.npz"
        digest = sha(folder / "model.pt")
        if dest.exists():
            with np.load(dest) as f:
                assert f["model"] == digest and f["program"] == sha(Path(__file__))
            continue
        report, model, pool, residual, step = code_audit.load_run(folder, device)
        a = report["args"]
        assert (ROOT / a["bank"]).resolve() == BANK and a["t1key"] == KEYS[0]
        assert step == 20000 and pool.units == 8 and residual and a["pool"] == "tail"
        model.requires_grad_(False)
        pool.requires_grad_(False)
        results = [run_view(model, pool, i, d, args.batch) for i, d in enumerate(data)]
        raw, z, metrics, ratios, err = map(np.stack, zip(*results))
        assert raw.shape == (2, N, 8) and metrics.shape == (2, N, 4)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, model=digest, program=sha(Path(__file__)), raw=raw, z=z, metrics=metrics,
                 ratios=ratios, residual_error=err, batch=args.batch, torch_version=str(torch.__version__))
        tmp.replace(dest)
        print(name, f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

