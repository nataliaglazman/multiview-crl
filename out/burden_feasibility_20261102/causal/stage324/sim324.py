"""Stage 324, before any result: how often do the three questions come out "yes" on made-up people? Uses the scorer's own functions.

    python sim324.py direct.json [--reps 60] [--jobs 6]

direct.json: covariances over people (no one's values) of the direct measurements: FreeSurfer's cortex and tau and amyloid PET, left minus
right in the five pairs, 443 people with all three. Made-up people have that structure; the codes see the tissue with r = ``reads``.
Worlds: as measured; one cause of the whole side only; amyloid linked as strongly as tau; no link at all.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage322"), str(HERE.parent / "stage320")]
import place324 as P  # noqa: E402

TAU, BOTH = 607, 556  # people with tau PET; with both


def structure(path):
    """The 15 x 15 correlations (tissue, tau, amyloid; five pairs each) after age, sex and APOE4."""
    low = json.loads(Path(path).read_text())["cov"]
    c = np.zeros((len(low), len(low)))
    for i, row in enumerate(low):
        c[i, : i + 1] = c[: i + 1, i] = row
    at = [*range(3, 13), *range(18, 23)]  # of: 3 covariates, tissue, tau, tau's level, amyloid, amyloid's level
    m = c[np.ix_(at, at)] - c[np.ix_(at, range(3))] @ np.linalg.inv(c[:3, :3]) @ c[np.ix_(range(3), at)]
    return m / np.sqrt(np.outer(np.diag(m), np.diag(m)))


def one_cause(t, sweeps=500):
    """The row effect x column effect that fits the cells off the diagonal best."""
    off, v = np.where(np.eye(5, dtype=bool), 0, t), np.ones(5)
    for _ in range(sweeps):
        u = off @ v / ((v**2).sum() - v**2)
        v = off.T @ u / ((u**2).sum() - u**2)
    return np.outer(u, v)


def world(m, kind, reads, shared=0.2):
    w = m.copy()
    for start in (5, 10):
        t = m[:5, start : start + 5]
        if kind == "whole side only":
            t = one_cause(t)
        if kind == "no link":
            t = 0 * t
        if kind == "amyloid as tau":
            t = m[:5, 5:10]
        w[:5, start : start + 5] = reads * t
    w[5:, :5] = w[:5, 5:].T
    w[:5, :5] = reads**2 * m[:5, :5] + (1 - reads**2) * ((1 - shared) * np.eye(5) + shared)
    e, v = np.linalg.eigh(w)
    return (v * np.clip(e, 1e-6, None)) @ v.T


def run(m, kind, reads, reps, seed):
    rng, out = np.random.default_rng([324, seed, int(100 * reads), len(kind)]), []
    low = np.linalg.cholesky(world(m, kind, reads))
    for _ in range(reps):
        x, z = rng.standard_normal((TAU, 15)) @ low.T, rng.standard_normal((TAU, 5))
        one = P.links(x[:, :5], x[:, 5:10], P.resamples(TAU, 400, int(rng.integers(1 << 30))), z)
        two = P.links(x[:BOTH, :5], x[:BOTH, 5:10], P.resamples(BOTH, 400, int(rng.integers(1 << 30))), z[:BOTH], x[:BOTH, 10:])
        got = [P.told(v) for v in (one["tau"], two["difference"], one["place"], two["amyloid"], two["amyloid beside tau"])]
        out.append([[g["low"] > 0, g["se"]] for g in got])
    return kind, reads, out


def main():
    from joblib import Parallel, delayed

    ap = argparse.ArgumentParser()
    ap.add_argument("direct")
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    t0, m = time.time(), structure(a.direct)
    kinds = {"as measured": (0.2, 0.3, 0.4, 0.5, 0.6), "whole side only": (0.3, 0.5), "amyloid as tau": (0.3, 0.5), "no link": (0.3, 0.5)}
    done = Parallel(n_jobs=a.jobs)(delayed(run)(m, k, q, a.reps, s) for k, qs in kinds.items() for q in qs for s in range(5))
    print(f"share of {5 * a.reps} made-up studies that say yes (typical standard error); {TAU} people with tau PET, {BOTH} with both")
    print(f"{'world':16s} codes read  1 side          2 tau, not amyloid  3 place         amyloid alone   amyloid beside tau")
    for k, qs in kinds.items():
        for q in qs:
            x = np.array([r for kk, qq, o in done if (kk, qq) == (k, q) for r in o], float)
            print(f"{k:16s} r {q:.1f}       " + "    ".join(f"{x[:, i, 0].mean():.2f} ({np.median(x[:, i, 1]):.3f})" for i in range(5)))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
