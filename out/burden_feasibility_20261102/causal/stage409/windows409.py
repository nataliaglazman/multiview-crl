"""Stage 409: stage 398's way without a network (over398.py and shared398.py, the same formulas, any scan size), processor only.
  python windows409.py BANK OUT.npz N_TRAIN PROCS [ROWS]      ROWS: only the first people of training and of the others, for the quick pass"""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

VIEWS, SPLITS, SIDE, LEAST, TOP, KEEP, OUT = ("t1", "flair"), ("train", "val", "test"), 16, 200, 32, 4, int(os.environ.get("S409_OUT", 64))   # OUT: loud whole-brain patterns taken out
WIDTHS, PENALTIES = (.03, .1, .3), np.logspace(-4, 2, 13)
LEFT = {}


def kernel(a, b, w):
    d = np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 0) / a.shape[1]
    return np.exp(-w * d) + a @ b.T / a.shape[1]


def loud(y, y_new, k):
    from scipy.linalg import eigh
    n = len(y)
    k = min(k, n - 1)
    lam, u = eigh((y @ y.T).astype(np.float64), subset_by_index=[n - k, n - 1])
    lam, u = lam[::-1], u[:, ::-1]
    return u * np.sqrt(n), (y_new @ y.T).astype(np.float64) @ u / np.sqrt(lam) / np.sqrt(lam / n)


def predictor(g, g_new, gram):
    """over398.predictor: weights on the training scans; training people without their own scan."""
    total, best = np.trace(gram), (np.inf,)
    for w in WIDTHS:
        lam, q = np.linalg.eigh(kernel(g, g, w))
        for a in PENALTIES:
            inv = (q / (lam + a)) @ q.T
            err = float(((inv @ gram) * inv).sum(1) @ (1 / np.diag(inv) ** 2) / total)
            if err < best[0]:
                best = (err, w, a, inv)
    err, w, a, inv = best
    return -inv / np.diag(inv)[:, None] + np.eye(len(g)), kernel(g_new, g, w) @ inv, (err, w, float(a))


def patterns(x, x_new):
    """The loudest patterns of a cube, learned on x: x's numbers at unit spread, the new people's at natural size, the spreads."""
    from scipy.linalg import eigh
    m = x.mean(0, dtype=np.float64).astype(np.float32)
    y, n = x - m, len(x)
    k = min(TOP, n - 1)
    lam, u = eigh((y @ y.T).astype(np.float64), subset_by_index=[n - k, n - 1])
    lam, u = lam[::-1], u[:, ::-1]
    if not lam[-1] > 1e-9 * lam[0]:   # not SystemExit: that ends a worker without a word and the pool waits for ever
        raise ValueError("a cube has fewer patterns than asked for")
    w, sd = y.T @ (u / np.sqrt(lam)).astype(np.float32), np.sqrt(lam / n)
    return (y @ w).astype(np.float64), ((x_new - m) @ w).astype(np.float64), sd


def cube(place):
    from threadpoolctl import threadpool_limits
    got = {}
    with threadpool_limits(limits=1):
        for v in VIEWS:
            a, b, at, size = LEFT[v]
            i, j, k = np.unravel_index(at, (size,) * 3)
            on = np.flatnonzero((i >= place[0]) & (i < place[0] + SIDE) & (j >= place[1]) & (j < place[1] + SIDE) & (k >= place[2]) & (k < place[2] + SIDE))
            if len(on) < LEAST:
                return None
            try:
                got[v] = patterns(a[:, on], b[:, on])
            except ValueError:
                if len(a) > 32:
                    raise
                return None   # the quick pass over 8 people only
        (a, a_new, sa), (b, b_new, sb) = (got[v] for v in VIEWS)
        u, c, w = np.linalg.svd((a / sa).T @ (b / sb) / len(a))
        out = {"loudest": [np.concatenate([p[:, :2], q[:, :2]]) for p, q in ((a, a_new), (b, b_new))]}
        out["pairs"] = [np.concatenate([p / s, q / s]) @ t[:, :KEEP] for p, q, s, t in ((a, a_new, sa, u), (b, b_new, sb, w.T))]
        r = [float(np.corrcoef(*(x[len(a):, 1] for x in out["pairs"]))[0, 1])]
        return out, float(c[1]), r[0]


def main():
    bank, out, n, procs = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    few, t0, notes = [int(x) for x in sys.argv[5:]], time.time(), {}
    for v in VIEWS:
        parts = [np.load(bank / f"{s}_{v}.npy", mmap_mode="r") for s in SPLITS]
        if few:
            parts = [parts[0][:few[0]], parts[1][:few[1]]]
        size = parts[0].shape[-1]
        scans = np.concatenate([np.asarray(p).reshape(len(p), -1) for p in parts])
        first = scans[:n]
        at = np.flatnonzero(first.max(0) != first.min(0))
        x = scans[:, at].astype(np.float32)
        del scans, first
        x -= x[:n].mean(0, dtype=np.float64).astype(np.float32)
        y, y_new = x[:n], x[n:]
        left, new, note = predictor(*loud(y, y_new, OUT), (y @ y.T).astype(np.float64))
        LEFT[v] = y - left.astype(np.float32) @ y, y_new - new.astype(np.float32) @ y, at, size
        notes[v] = {"left-out error, share of the variance": note[0], "width": note[1], "penalty": note[2]}
        print(f"{time.time() - t0:.0f} s {v}: the curve is taken out", flush=True)
    places = [(a, b, c) for s in (0, 8) for a in range(s, size - SIDE + 1, SIDE) for b in range(s, size - SIDE + 1, SIDE) for c in range(s, size - SIDE + 1, SIDE)]
    with mp.get_context("fork").Pool(procs) as pool:
        rows = [r for r in pool.map(cube, places, chunksize=1) if r]
    notes |= {"cubes": len(rows), "match of pair 2, median over cubes: training, new": [float(np.median([r[k] for r in rows])) for k in (1, 2)]}
    codes = {"loudest2": [np.concatenate([r[0]["loudest"][v] for r in rows], 1) for v in (0, 1)], **{f"pairs{q}": [np.concatenate([r[0]["pairs"][v][:, :q] for r in rows], 1) for v in (0, 1)] for q in (2, 4)}}
    tmp = out.with_name(f".{out.name}")
    np.savez(tmp, notes=json.dumps(notes), **{k: np.stack(x) for k, x in codes.items()})
    tmp.rename(out)
    print(f"{time.time() - t0:.0f} s WINDOWS DONE {json.dumps(notes)}", flush=True)


if __name__ == "__main__":
    main()
