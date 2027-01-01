"""Stage 448, the second look: written without inner448.py's functions for the sums. Processor only.   python again448.py O --adni A
1. The ridge test for two codes: leftovers from one bordered linear system for each penalty, the penalty from the whole hat matrix. 2. Boxes to parcels, one box at a time. 3. A parcel's patterns by singular values; the same graph links by regressions. 4. The words again from the saved sums."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import brain434 as B
import inner448 as I
import numpy as np
from scipy.stats import f as F
from scipy.stats import norm


def raw(A, net, layer):
    folder = "stage406" if net[0] in "cau" else "stage437"
    with np.load(A / f"{folder}/{net}.npz") as d:
        x = d[layer].astype(np.float64)
    out = []
    for v in x:
        m, s = v[: I.N_TRAIN].mean(0), v[: I.N_TRAIN].std(0)
        on = s > 1e-6 * s.max()
        out.append(np.minimum(np.maximum((v[:, on] - m[on]) / s[on], -20), 20))
    return out


def left_over(k, C, y, fit, out):
    """GCV over the penalties, all by plain solves."""
    n, c = len(fit), C[fit][:, np.ptp(C[fit], axis=0) + (np.arange(C.shape[1]) == 0) > 0]
    co = C[out][:, np.ptp(C[fit], axis=0) + (np.arange(C.shape[1]) == 0) > 0]
    kk, p = k[np.ix_(fit, fit)], np.eye(n) - c @ np.linalg.solve(c.T @ c, c.T)
    size, best, keep = np.trace(p @ kk @ p) / (n - c.shape[1]), np.full(y.shape[1], np.inf), np.zeros((len(out), y.shape[1]))
    for lam in I.LAMBDAS * size:
        big = np.block([[kk + lam * np.eye(n), c], [c.T, np.zeros((c.shape[1],) * 2)]])
        inv = np.linalg.inv(big)
        hat = np.column_stack([kk, c]) @ inv[:, :n]
        e = y[fit] - hat @ y[fit]
        score = (e**2).sum(0) / (n - np.trace(hat)) ** 2
        r = y[out] - np.column_stack([k[np.ix_(out, fit)], co]) @ (inv[:, :n] @ y[fit])
        keep[:, score < best] = r[:, score < best]
        best = np.minimum(score, best)
    return keep


def main():
    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    A, O, far = a.adni, a.o, {}
    d = B.cohort(A / "stage434")
    first, pool = np.flatnonzero(d.fs & ~d.held), np.flatnonzero(d.fs & d.held)
    every, rows = np.r_[first, pool], d.rows[np.r_[first, pool]]
    age = (d.z[every, 0] - 73) / 8
    C = np.column_stack([np.ones(len(every)), ~d.held[every], age, age**2, d.z[every, 1]]).astype(float)
    y = B.drivers(d, every, [*B.seven_at(), *range(d.fs_y.shape[1])])
    folds = np.random.default_rng([448, 1]).permutation(len(pool)) % I.FOLDS
    r = np.random.default_rng([448, 3, 0])  # the first round's people and noise
    who = r.permutation(len(pool))[: min(I.P_SIZE(A), round(.9 * len(pool)))]
    r.standard_normal((len(pool), max(I.KS)))
    e1, e2 = (r.standard_normal((len(every), 7 * I.INNER)) for _ in range(2))
    base, base0 = I.base_of(d, every), C
    far["what is adjusted for"] = float(np.abs(base - base0).max())
    for net, layer in (("c42", "p8"), ("a1", "code")):
        x = np.column_stack([v[rows] for v in raw(A, net, layer)])
        k = x @ x.T
        mine = I.Left(I.table(O, f"{layer}_{net}", "both")[np.ix_(rows, rows)], base, len(first), folds)
        for s in (.05, .30):
            two, one = [], []
            for e in (e1, e2):
                m = np.sqrt(s) * np.repeat(y[:, :7], I.INNER, axis=1) + np.sqrt(1 - s) * e
                one.append(mine.of(mine.ready(m), len(pool))[0])
                l = np.zeros((len(pool), m.shape[1]))  # noqa: E741
                for f in range(I.FOLDS if s == .30 else 1):
                    out = len(first) + np.flatnonzero(folds == f)
                    l[folds == f] = left_over(k, C, m, np.setdiff1d(np.arange(len(every)), out), out)
                two.append(l)
            on = folds < (I.FOLDS if s == .30 else 1)
            off = [np.abs(p - q)[on].max(0) for p, q in zip(one, two)]
            far[f"leftovers, {layer} {net}, {s}: largest, share of markers over 1e-3"] = [float(np.max(off)), float(np.mean(np.array(off) > 1e-3))]
            if s == .30:
                t = (two[0] * two[1])[who]
                z = np.abs(t.sum(0) / np.sqrt((t * t).sum(0)))
                far[f"tests that differ, {layer} {net}"] = float(np.mean((z > norm.ppf(.975)) != I.wrong_of(*one, who)[0][1]))
    with np.load(A / "stage212/parcels212.npz") as f, np.load(Path(__file__).resolve().parents[1] / "stage330/maps330.npz") as g:
        small, big = f["GEO256"], g["GEO16"]
    mine = np.array([np.bincount(big[small == b][big[small == b] >= 0], minlength=16).argmax() for b in range(small.max() + 1)])
    far["boxes given to another parcel"] = int((mine != I.box_parcels(A)[0]).sum())
    x = np.load(A / "stage406/c42.npz")["p8"].astype(np.float64)
    where, got, k = np.repeat(mine, x.shape[2] // len(mine)), B.take(O / "local/contrastive_42.npz"), 3
    worst = 1.0
    for g in range(16):
        two = []
        for v in range(2):
            z = x[v][:, where == g]
            m, s = z[: I.N_TRAIN].mean(0), z[: I.N_TRAIN].std(0)
            z = np.clip((z[:, s > 1e-6 * s.max()] - m[s > 1e-6 * s.max()]) / s[s > 1e-6 * s.max()], -20, 20)
            z = z - z[: I.N_TRAIN].mean(0)
            z = z / np.where((q_ := z[: I.N_TRAIN].std(0)) > 0, q_, 1)
            w, u = np.linalg.eigh(z[: I.N_TRAIN].T @ z[: I.N_TRAIN]) if z.shape[1] <= 1500 else (None, np.linalg.svd(z[: I.N_TRAIN], full_matrices=False)[2][::-1].T)
            two.append((z @ u[:, ::-1][:, :k])[d.rows])
        for v in range(2):  # the same space: every pattern of the job is a mix of these three
            p, t = got[f"main|{k}"][v, g], np.column_stack([np.ones(len(d.rows)), two[v]])
            worst = min(worst, float((1 - (p - t @ np.linalg.lstsq(t, p, rcond=None)[0]).var(0) / p.var(0)).min()))
    far["parcel patterns, smallest share explained by the second way"] = worst
    use = B.set_of(d, "blood", "unseen", "two")
    P = [v[use] for v in got[f"main|{k}"][0]]
    ones = np.column_stack([np.ones(len(use)), B.ages(d, use)[:, 1]])
    import engine446 as E
    t, off = E.Graph(P, ones, 2), 0.0
    for i, j in list(combinations(range(16), 2))[::7]:
        s = [g for g in range(16) if g not in (i, j)][:2]
        z = np.column_stack([ones, *(P[g] for g in s)])
        e = [v - z @ np.linalg.lstsq(z, v, rcond=None)[0] for v in (P[i], P[j])]
        c = np.linalg.svd(np.linalg.qr(e[0])[0].T @ np.linalg.qr(e[1])[0], compute_uv=False)
        lam, n = np.prod(1 - c**2), len(use) - z.shape[1]
        h = np.sqrt((k**4 - 4) / (2 * k * k - 5))
        d1, d2 = k * k, (n - (2 * k + 1) / 2) * h - k * k / 2 + 1
        off = max(off, abs(F.sf((1 - lam ** (1 / h)) / lam ** (1 / h) * d2 / d1, d1, d2) - t.p(i, j, np.array([sum(1 << g for g in s)]))[0]))
    far["parcel links, p by regressions"] = float(off)
    whole, diff = json.loads((O / "whole.json").read_text()), []
    for w in ("seven", "all"):
        v = []
        for net in "ca":
            for s in I.SIX:
                f = B.take(O / f"local/whole_p8_{net}{s}_both_all.npz")
                v.append(np.mean([f[f"share_{w}"][h].mean(0).sum() / f[f"before_{w}"][h].sum() for h in range(len(I.STRENGTHS))]))
        diff.append(abs(np.mean(v[:6]) - np.mean(v[6:]) - whole["gaps"]["8 mm layer: contrastive - autoencoder|both|all"][w]["false association left"]["gap"]))
    far["main gap from the saved sums"] = float(max(diff))
    left = [v for q, v in far.items() if q.startswith("leftovers")]
    ok = all(v[1] <= .01 for v in left) and all(v <= .01 for q, v in far.items() if q.startswith("tests that differ")) and far["what is adjusted for"] < 1e-9 and far["boxes given to another parcel"] == 0 and worst > 1 - 1e-6 and off < 1e-6 and far["main gap from the saved sums"] < 1e-4
    B.write(O / "again.json", {"differences": far, "ok": bool(ok)})
    print("AGAIN", json.dumps(far), ok, flush=True)


if __name__ == "__main__":
    main()
