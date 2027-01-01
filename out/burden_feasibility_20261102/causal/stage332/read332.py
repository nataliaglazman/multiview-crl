"""Stage 332: how well each own part can be read from the codes of the 1,000 held-out scenes. Works on a processor and on a graphics card.

    python read332.py <run folder> [--steps 20000,40000,50000] [--device cuda]     writes reads.npz (step x run x look x factor) and prints the lower look

The reader is stage 326's (read326.py): kernel ridge, code and own parts standardized, five folds, the kernel's width and the ridge strength chosen for every
own part by three folds inside each. It uses the kernels on the whole code; the mixtures of two widths, made there for codes in blocks, are left out.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold

import scenes332 as S

WIDTHS = (.01, .03, .1, .3, 1., 3., 10.)   # gamma = c / units
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1., 10.)


def read(code, own, device="cpu"):
    """code: scenes x units; own: scenes x factors. The R2 of each own part."""
    put = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)
    flat = lambda a: (a - a.mean(0)) / a.std(0, unbiased=False).clamp_min(1e-12)
    x, y = flat(put(code)), flat(put(own))
    apart = torch.cdist(x, x) ** 2
    kernels = torch.stack([torch.exp(-c / x.shape[1] * apart) for c in WIDTHS])
    ridge = put(ALPHAS)[:, None, None, None] * torch.eye(len(x), dtype=torch.float64, device=device)   # strength x 1 x scene x scene
    out = torch.empty_like(y)
    for train, test in KFold(5, shuffle=True, random_state=0).split(np.empty(len(x))):
        score = 0
        for a, b in KFold(3).split(train):
            i, o = put(train[a]).long(), put(train[b]).long()
            inside = kernels[:, i][:, :, i] + ridge[:, :, :len(i), :len(i)]   # strength x kernel x scene x scene
            weights = torch.cholesky_solve(y[i].expand(*inside.shape[:2], -1, -1), torch.linalg.cholesky(inside))
            wrong = (kernels[:, o][:, :, i] @ weights - y[o]).square().sum(2)
            score = score + 1 - wrong / (y[o] - y[o].mean(0)).square().sum(0)
        best = score.flatten(0, 1).argmax(0)
        i, o = put(train).long(), put(test).long()
        for setting in best.unique():
            k, parts = kernels[setting % len(WIDTHS)], (best == setting).nonzero()[:, 0]
            inside = k[i][:, i] + ALPHAS[setting // len(WIDTHS)] * torch.eye(len(i), dtype=torch.float64, device=device)
            answer = k[o][:, i] @ torch.cholesky_solve(y[i][:, parts], torch.linalg.cholesky(inside))
            out[o[:, None], parts] = answer
    return (1 - (y - out).square().sum(0) / (y - y.mean(0)).square().sum(0)).cpu().numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--steps", default="")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    got, own = np.load(a.run / "run.npz"), S.held_out_parts()["own"]
    steps = [int(s) for s in a.steps.split(",")] if a.steps else got["steps"].tolist()
    codes = got["codes"][[got["steps"].tolist().index(s) for s in steps]]
    r2 = np.array([[[read(look, own, a.device) for look in run] for run in step] for step in codes])
    np.savez(a.run / "reads.npz", steps=np.array(steps), r2=r2)
    print(f"{a.run.name}: own parts, R2, the lower of the two looks, median of {r2.shape[1]} run(s) (how many hold it)")
    print("  step   " + " ".join(f"{f:>9s}" for f in S.FACTORS))
    for step, r in zip(steps, r2.min(2)):
        print(f"  {step:6d} " + " ".join(f"{np.median(v):5.2f} ({(v >= .4).sum()})" for v in r.T), flush=True)
