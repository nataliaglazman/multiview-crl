"""Stage 313, described pairs only: how much can the fair cut read when nothing is planted, at the widths of stage 311's pairs?
C1 against A1: all four codes have 64 units. R1 against A1: 512 against 64, the 2 mm codes 512. Stage 313's made-up worlds,
with narrower codes; written after stage 315's simulation showed a higher floor at 64 units, before any result of stage 313.
  python sim_pairs.py OUT.json [--jobs 8]"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

import sim313 as M
import split311 as X
import split313 as Y
from sim311 import harmonics, mixing

PAIRS = {"C1 against A1 (all 64 units)": dict.fromkeys(M.KINDS, 64), "R1 against A1 (512 against 64; 2 mm codes 512)": {**dict.fromkeys(M.KINDS, 512), "P1": 64}}
DRAWS = {"nothing": 12, "both scans .05": 4}


def make(rng, world, noise, units):
    """sim313.make with a width for each kind of code."""
    n = M.N_TRAIN + M.N_NEW
    _, planted, where = M.WORLDS[world]
    held = {**M.HELD, "planted": {"R1": where}}
    c = rng.standard_normal((n, 12))
    seen = c + .3 * rng.standard_normal(c.shape)
    single = [rng.standard_normal((n, 6)) for _ in range(2)]
    extra = {k: rng.standard_normal((n, 4)) for k in held}
    out = {}
    for kind in M.KINDS:
        u, out[kind] = units[kind], {}
        for s in X.SEEDS:
            sides = []
            for v in range(2):
                z = (seen @ mixing(rng, 12, u) + .3 * harmonics(seen) @ mixing(rng, 6, u)
                     + (1 / 3 if kind in M.CONTRASTIVE else 1) * single[v] @ mixing(rng, 6, u)
                     + noise * .6 * rng.standard_normal((n, 6)) @ mixing(rng, 6, u)
                     + noise * .3 * np.sqrt(64 / u) * rng.standard_normal((n, u)))
                base = X.ss(z)
                for k, who in held.items():
                    share = planted if k == "planted" else M.SHARE
                    if share == 0 or v not in who.get(kind, ()):
                        continue
                    t = (extra[k] + .3 * rng.standard_normal(extra[k].shape)) @ mixing(rng, 4, u)
                    z = z + np.sqrt(share / (1 - share) * base / X.ss(t)) * t
                sides.append(X.standardized(z[:M.N_TRAIN], z[M.N_TRAIN:]))
            out[kind][s] = tuple(np.stack([side[i] for side in sides]) for i in (0, 1))
    return out


def draw(job):
    pair, world, noise, seed = job
    codes = make(np.random.default_rng(seed), world, noise, PAIRS[pair])
    labels, counts, per = X.fold_labels(M.N_TRAIN), X.resample_counts(M.N_NEW, 200), {}
    for s in X.SEEDS:
        got, _, _ = Y.target(codes, "R1", "P1", s, 0, labels, counts, control=False)
        for name, value in got.items():
            per.setdefault(name, {})[(s, 0)] = value
    return {"pair": pair, "world": world, "noise": noise, "seed": seed, **{k: X.over_seeds(v)[0] for k, v in per.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    jobs = [(pair, w, n, 313500 + 1000 * i + 100 * j + 20 * k + q) for i, pair in enumerate(PAIRS) for j, (w, d) in enumerate(DRAWS.items()) for k, n in enumerate(M.NOISE) for q in range(d)]
    t0 = time.time()
    with Pool(a.jobs) as pool:
        rows = pool.map(draw, jobs, chunksize=1)
    json.dump(rows, open(a.out, "w"))
    print(f"{len(rows)} draws, {time.time() - t0:.0f} s")
    for pair in PAIRS:
        for w in DRAWS:
            for n in M.NOISE:
                r = [x for x in rows if (x["pair"], x["world"], x["noise"]) == (pair, w, n)]
                only = [x["only"] for x in r]
                print(f"{pair} | {w} | noise {n}: 2 mm {np.mean([x['coarse'] for x in r]):.3f}, only {np.mean(only):.4f}, 95th percentile {np.percentile(only, 95):.4f}, largest {max(only):.4f}, "
                      f"from the other scan {np.mean([x['from_other_scan'] for x in r]):.4f}")
