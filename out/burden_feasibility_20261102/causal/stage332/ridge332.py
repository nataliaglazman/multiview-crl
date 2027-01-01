"""Stage 332: do the pictures show each own part at all? A reader trained with labels: ridge regression on the raw pixels. No network is trained.

    python ridge332.py disc10 [stripes10 ...]     R2 of every own part on the 1,000 held-out scenes, learned from 10,000 other scenes
"""
import sys

import numpy as np
import torch

import scenes332 as S

COUNT, ALPHAS = 10_000, 10. ** np.arange(-6, 0)


def fit(gram, cross, alpha):
    return torch.cholesky_solve(cross, torch.linalg.cholesky(gram + alpha * torch.eye(len(gram), dtype=gram.dtype)))


def read(x, y, t, target):
    """The ridge strength is chosen for every own part on a fifth of the scenes, then all of them are used."""
    centre, level, half = x.mean(0), y.mean(0), len(x) // 5
    x, t, y = x - centre, t - centre, y - level
    first, rest = x[:half].T @ x[:half], x[half:].T @ x[half:]
    first_y, rest_y = x[:half].T @ y[:half], x[half:].T @ y[half:]
    wrong = torch.stack([(x[:half] @ fit(rest / (len(x) - half), rest_y / (len(x) - half), a) - y[:half]).square().mean(0) for a in ALPHAS])
    best, out = wrong.argmin(0), torch.empty(len(t), y.shape[1], dtype=x.dtype)
    for k in best.unique():
        parts = best == k
        out[:, parts] = t @ fit((first + rest) / len(x), (first_y + rest_y)[:, parts] / len(x), ALPHAS[k])
    return 1 - ((out + level - target) ** 2).mean(0) / target.var(0, unbiased=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    train = S.parts("calibrate", 1, 0, COUNT)
    y, target = torch.as_tensor(train["own"]), torch.as_tensor(S.held_out_parts()["own"])
    for name in sys.argv[1:]:
        x, t = S.compose(train, S.SETS[name]), S.held_out(name)["pictures"]
        for l, look in enumerate(S.LOOKS):
            r2 = read(x[:, l].flatten(1).double(), y, t[:, l].flatten(1).double(), target)
            print(f"{name:10s} {look:8s} " + " ".join(f"{f} {float(v):.2f}" for f, v in zip(S.FACTORS, r2)), flush=True)
