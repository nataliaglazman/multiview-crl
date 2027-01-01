"""Stage 445: "left" and "kept" of S and D counted again, without score445.py: its own draws, its own reader (every penalty tried by solving the system, no eigenvectors), its own averages.
   python second445.py OUT.json --adni A ... stage 371's input flags"""
import argparse
import json
import math
import zlib
from pathlib import Path

import numpy as np
import torch

import all371 as X  # the table of measures only
import both304 as B
from code_to_code import FOLD_SEED

dev = "cuda" if torch.cuda.is_available() else "cpu"
family_size = {"SV": 48, "SA": 69, "CV": 68, "TA": 68}


def inverse(k):
    return torch.cholesky_inverse(torch.linalg.cholesky(k))


def adjusted(code, a, m, d, folds):
    """What is left of the exposure, of M + noise and of d; settings from the leave-one-out errors of the whole outcome."""
    left = [a.clone(), m.clone(), d.clone()]
    n = len(code)
    for f in range(5):
        test = torch.tensor(folds == f, device=dev)
        x, z = code[~test], code[test]
        mu, sd = x.mean(0), x.var(0, correction=0).sqrt()
        x, z = (x - mu) / (sd + 1e-12), (z - mu) / (sd + 1e-12)
        k, one = len(x), torch.eye(len(x), dtype=torch.float64, device=dev)
        y = m[~test] + d[~test]
        gram, cross = x @ x.T, z @ x.T
        centre = one - 1 / k
        # the first reader: residual maker R = C (G + aI)^-1 a C (C: means out); leave-one-out error = residual / R's diagonal
        makers, errors = [], []
        for p in range(17):
            pen = 10 ** (-3 + p / 2)
            r = pen * centre @ inverse(gram + pen * one) @ centre
            errors.append((((r @ y) / r.diagonal()[:, None]) ** 2).sum(0))
        first = torch.stack(errors).argmin(0)
        rest = torch.empty_like(y)
        for p in first.unique().tolist():
            pen, j = 10 ** (-3 + p / 2), first == p
            rest[:, j] = pen * (centre @ (inverse(gram + pen * one) @ (centre @ y[:, j])))
        sq = torch.cdist(x, x) ** 2
        far = torch.cdist(z, x) ** 2
        errors, settings = [], []
        for w in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
            kern = torch.exp(-w * sq / x.shape[1])
            for pen in (1e-3, 1e-2, 1e-1, 1, 10, 100):
                r = pen * inverse(kern + pen * one)
                errors.append((((r @ rest) / r.diagonal()[:, None]) ** 2).sum(0))
                settings.append((w, pen))
        second = torch.stack(errors).argmin(0)
        for t, whole in zip(left, (a, m, d)):  # fitted on the data as they are, never on what an earlier fold has left
            fit = whole[~test]
            mean = fit.mean(0)
            guess, over = torch.empty_like(whole[test]), torch.empty_like(fit)
            for p in first.unique().tolist():
                j, pen = first == p, 10 ** (-3 + p / 2) / 10
                dual = inverse(gram + pen * one) @ (fit[:, j] - mean[j])
                guess[:, j], over[:, j] = mean[j] + cross @ dual, pen * dual
            for q in second.unique().tolist():
                j, (w, pen) = second == q, settings[q]
                guess[:, j] += torch.exp(-w * far / x.shape[1]) @ (inverse(torch.exp(-w * sq / x.shape[1]) + pen / 10 * one) @ over[:, j])
            t[test] -= guess
    return left


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    for flag in B.FLAGS:
        p.add_argument(flag, type=Path if flag == "--adni" else str)
    a = p.parse_args()
    ids = [np.load(a.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")]
    names, rows, y, held, _ = X.table((ids[0], np.concatenate(ids[1:])), a)
    n, total = len(rows), sum(map(len, ids))
    d = np.random.default_rng([445, 1]).random(total)[rows]
    d = (d - d.mean()) / math.sqrt(((d - d.mean()) ** 2).mean())
    folds = np.empty(n, int)
    for f, who in enumerate(np.array_split(np.random.default_rng(FOLD_SEED).permutation(n), 5)):
        folds[who] = f
    conf, damage, plain, top, bottom = {}, {}, 0.0, 0.0, 0.0
    codes = {}
    for t in [f"{k}_s{s}" for k in "SD" for s in (1, 2, 3)]:
        with np.load(a.adni / f"stage445/codes/{t}.npz") as z:
            codes[t] = torch.tensor(np.concatenate([z["study"][0, rows], z["study"][1, rows]], 1), dtype=torch.float64, device=dev)
        conf[t] = damage[t] = 0.0
    there = torch.tensor(held, device=dev)
    for start in range(0, len(names), 64):
        some, A, M = names[start : start + 64], [], []
        for x in some:
            m = y[:, names.index(x)]
            m = (m - m.mean()) / m.std()
            r = np.random.default_rng([445, zlib.crc32(x.encode())])
            u, e = r.random((n, 100)), r.standard_normal((n, 100))
            A.append((u < 0.1 + 0.8 / (1 + np.exp(-(m + 3 * d))[:, None])).astype(float))
            M.append(m[:, None] + e)
            whole = 1 / (1 + np.exp(-np.add.outer(m, 3 * d)))
            q, w = 0.1 + 0.8 * whole, 1 / (4 * family_size[x[-2:]])
            top += w * np.mean(q @ d / n)
            bottom += w * np.mean(q.mean(1) - q.mean(1) ** 2)
            b, c = A[-1][held], M[-1][held]
            plain += w * abs(np.mean([np.cov(b[:, k], c[:, k], bias=True)[0, 1] / b[:, k].var() for k in range(100)]))
        A, M = (torch.tensor(np.hstack(v), device=dev) for v in (A, M))
        for t, code in codes.items():
            ra, rm, rd = (v[there] for v in adjusted(code, A, M, torch.tensor(d, device=dev)[:, None].repeat(1, A.shape[1]), folds))
            size = (ra**2).sum(0)
            for i, x in enumerate(some):
                k, w = slice(100 * i, 100 * i + 100), 1 / (4 * family_size[x[-2:]])
                conf[t] += w * abs(float(((ra * rm).sum(0) / size)[k].mean()))
                damage[t] += w * float(((ra * rd).sum(0) / size)[k].mean())
    got = {t: [conf[t] / plain, damage[t] / (top / bottom)] for t in codes}
    a.out.write_text(json.dumps(got))
    print("SECOND DONE")


if __name__ == "__main__":
    main()
