"""Stage 375's recount, written apart from score375.py (only the people and the measures come from its reader).

    python recount375.py kept ADNI OUT.json            # both main numbers again from the kept reads
    python recount375.py refit ADNI OUT.json --anchors CSV --freesurfer CSV --manifest CSV      # a second reader, own folds and settings
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

MTL = "ST29SV ST88SV ST12SV ST71SV ST24CV ST24TA ST83CV ST83TA ST44CV ST44TA ST103CV ST103TA".split()
SIDES = {"FF": ("FF_s421", "FF_s422", "FF_s12"), "FS": ("FS_s42", "FS_s1", "FS_s2"), "FV": ("FV_s42", "FV_s1", "FV_s2")}
QUESTIONS = {"B": ("FS", MTL), "A": ("FV", MTL[:2])}


def kept(adni, out):
    names = json.loads((adni / "stage330" / "score_r2.json").read_text())["names"]
    res = {}
    for q, (x, wanted) in QUESTIONS.items():
        cols, point, draws = [len(names) + names.index(w) for w in wanted], 0.0, np.zeros(1000)
        for side, sign in ((x, 1), ("FF", -1)):
            for label in SIDES[side]:
                r = pickle.loads((adni / "stage375" / "parts" / f"{label}.pkl").read_bytes())["result"]
                for scan in ("T1", "FLAIR"):
                    for c in cols:
                        w = sign / (3 * 2 * len(cols))
                        point += w * r["r2h"][scan]["kernel"][c]
                        draws += w * r["boot"][scan][:, c]
        s = np.sort(draws)
        at = lambda f: s[int(999 * f)] + (999 * f - int(999 * f)) * (s[int(999 * f) + 1] - s[int(999 * f)])
        res[q] = [float(point), float(at(0.025)), float(at(0.975))]
    out.write_text(json.dumps(res))
    print("KEPT", {q: [round(v, 4) for v in x] for q, x in res.items()}, flush=True)


def second_reader(x, y, folds):
    """Out-of-fold predictions. Per measure: ridge or one Gaussian kernel, and its penalty, with the least leave-one-out error on the fitting people."""
    pred = np.zeros_like(y)
    for test in folds:
        fit = np.setdiff1d(np.arange(len(y)), test)
        mu, sd = x[fit].mean(0), x[fit].std(0)
        a, b = (x[fit] - mu) / np.where(sd > 0, sd, 1), (x[test] - mu) / np.where(sd > 0, sd, 1)
        p = a.shape[1]
        inner, cross = a @ a.T / p, b @ a.T / p
        da, db = np.diag(inner), (b * b).sum(1) / p
        far, far_b = da[:, None] + da[None] - 2 * inner, db[:, None] + da[None] - 2 * cross
        centre = y[fit].mean(0)
        t = y[fit] - centre
        best = np.full(y.shape[1], np.inf)
        for g in (None, 0.1, 0.3, 1.0):
            k, kb = (inner, cross) if g is None else (np.exp(-g * far), np.exp(-g * far_b))
            row, whole = k.mean(0), k.mean()
            kb = kb - row[None] - kb.mean(1, keepdims=True) + whole
            k = k - row[None] - row[:, None] + whole
            lam, u = np.linalg.eigh(k)
            lam, ut = np.maximum(lam, 0), u.T @ t
            for alpha in np.logspace(-3, 3, 19):
                w = 1 / (lam + alpha)
                coef = u @ (w[:, None] * ut)
                diag = (u * u) @ w
                err = ((coef / diag[:, None]) ** 2).mean(0)
                for j in np.flatnonzero(err < best):
                    best[j] = err[j]
                    pred[test, j] = centre[j] + kb @ coef[:, j]
    return pred


def refit(adni, out, a):
    import score375 as X

    reader = X.Reader(a)
    m = len(reader.names)
    y = reader.y[:, [m + reader.names.index(w) for w in MTL]]
    n = len(y)
    folds = np.array_split(np.random.default_rng(37500).permutation(n), 5)
    new = np.arange(n) >= reader.people["train"]
    draws = np.random.default_rng(37501).integers(0, new.sum(), (1000, new.sum()))
    res = {}
    for side, runs in SIDES.items():
        point, boot = [], []
        for label in runs:
            with np.load(adni / "stage375" / "joined" / f"{label}.npz") as d:
                code = np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], axis=1)[:, reader.rows].astype(np.float64)
            for v in (0, 1):
                e = (y - second_reader(code[v], y, folds))[new] ** 2
                t = y[new]
                point.append(1 - e.sum(0) / ((t - t.mean(0)) ** 2).sum(0))
                boot.append(np.stack([1 - e[i].sum(0) / ((t[i] - t[i].mean(0)) ** 2).sum(0) for i in draws]))
        res[side] = (np.mean(point, axis=0), np.mean(boot, axis=0))
        print("refitted", side, flush=True)
    said = {}
    for q, (x, wanted) in QUESTIONS.items():
        c = [MTL.index(w) for w in wanted]
        d = (res[x][1] - res["FF"][1])[:, c].mean(1)
        said[q] = {"with": float(res[x][0][c].mean()), "second copy": float(res["FF"][0][c].mean()), "gain": [float((res[x][0] - res["FF"][0])[c].mean()), *map(float, np.percentile(d, [2.5, 97.5]))]}
    out.write_text(json.dumps(said, indent=1))
    print("REFIT", json.dumps(said), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("kept", "refit"))
    p.add_argument("adni", type=Path)
    p.add_argument("out", type=Path)
    for name in ("--anchors", "--freesurfer", "--manifest"):
        p.add_argument(name)
    a = p.parse_args()
    kept(a.adni, a.out) if a.what == "kept" else refit(a.adni, a.out, a)
