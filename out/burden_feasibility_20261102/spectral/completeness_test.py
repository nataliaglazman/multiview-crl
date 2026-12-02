"""Completeness check S3 (HANDOFF section 5; predictions written 1 Dec before any run). CPU only, no training.

A code that carries content only is complete exactly when the two views are independent given it
(paper/completeness-test.md). This checks that claim's test, the Generalised Covariance Measure (GCM; Shah & Peters
2020), on codes built directly, so their completeness is known.

Views as in spectral_sim.py: content c ~ N(0, I_4); view v reads factor i with its own noise, the two readings of
factor i correlating rho_i (factors 1-3 at .9, factor 4 at rho_w); each view mixed by its own fixed invertible map.
Codes, from view 1 only: complete = a fixed random invertible map of all four standardized readings; incomplete = the
same kind of map of readings 1-3 and the curve (y_1^2 - 1) / sqrt 2, so factor 4 is traded for a curve. Features: each
view's own input alone (p = 4), or with 60 independent noise features appended (p = 64).

GCM: split the subjects in half. On the first half regress each view's features on the standardized code (kernel ridge,
RBF, penalty and width by 3-fold CV over all features at once). On the second half form the residual products
R_ij = r1_i r2_j, standardize each, take T = max_ij |sqrt(m) mean(R_ij) / sd(R_ij)|, and calibrate T by a Gaussian
multiplier bootstrap (500 draws; Shah & Peters 2020, section 3.2). Reject at alpha = .05.

    python completeness_test.py grid OUT_DIR [--jobs 3] [--threads 2]
    python completeness_test.py report OUT_DIR
"""

import argparse
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

import spectral_sim as S

RHO_W = (0.2, 0.35, 0.5, 0.78)
SIZES = (500, 1000, 2000)
FEATURES = (4, 64)
CODES = ("complete", "incomplete")
REPLICATES = 10
ALPHA = 0.05
DRAWS = 500
STRONG = 0.9
CODE_SEEDS = {"complete": 200, "incomplete": 201}
GRID = {"alpha": [1e-3, 1e-2, 1e-1], "gamma": [0.03, 0.1, 0.3, 1.0]}


def data(rho_w, n, p, code, seed):
    """Views' features (n, p) each and the code (n, 4) from view 1, for one replicate."""
    rho = (STRONG, STRONG, STRONG, rho_w)
    gs = [S.mixing(4, s) for s in S.MIX_SEEDS]
    gen = torch.Generator().manual_seed(50_000 + seed)
    _, ys, xs = S.sample(n, rho, gs, gen)
    y = ys[0] * torch.sqrt(torch.tensor(rho))  # view 1's standardized readings
    if code == "incomplete":
        y = torch.cat([y[:, :3], (y[:, :1] ** 2 - 1) / math.sqrt(2)], 1)
    z = S.mixing(4, CODE_SEEDS[code])(y)
    feats = []
    for x in xs:
        if p > 4:
            x = torch.cat([x, torch.randn(n, p - 4, generator=gen)], 1)
        feats.append(x.numpy().astype(np.float64))
    return z.numpy().astype(np.float64), feats


def gcm(z, f1, f2, rng, draws=DRAWS):
    half = len(z) // 2
    scale = StandardScaler().fit(z[:half])
    za, zb = scale.transform(z[:half]), scale.transform(z[half:])
    residuals = []
    for f in (f1, f2):
        search = GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3).fit(za, f[:half])
        residuals.append(f[half:] - search.predict(zb))
    r1, r2 = residuals
    m = len(r1)
    prod = (r1[:, :, None] * r2[:, None, :]).reshape(m, -1)
    mu, sd = prod.mean(0), prod.std(0) + 1e-12
    t = float(np.abs(np.sqrt(m) * mu / sd).max())
    centred = (prod - mu) / sd
    boot = np.abs(rng.standard_normal((draws, m)) @ centred / np.sqrt(m)).max(1)
    return t, float((1 + (boot >= t).sum()) / (1 + draws))


def cell(job):
    rho_w, n, p, code, out, threads = job
    torch.set_num_threads(threads)
    if out.exists():
        return f"{out.name} exists"
    rows = []
    for seed in range(REPLICATES):
        z, (f1, f2) = data(rho_w, n, p, code, seed)
        t, pv = gcm(z, f1, f2, np.random.default_rng(60_000 + seed))
        rows.append({"seed": seed, "T": t, "p_value": pv, "reject": pv < ALPHA})
    result = {"rho_w": rho_w, "n": n, "p": p, "code": code, "replicates": rows,
              "rejection_rate": float(np.mean([r["reject"] for r in rows]))}
    out.write_text(json.dumps(result, indent=1))
    return f"rho_w {rho_w} N {n} p {p} {code}: rejected {result['rejection_rate']:.1f}"


def grid(folder, jobs, threads):
    folder.mkdir(parents=True, exist_ok=True)
    todo = [
        (r, n, p, c, folder / f"{c}_rho{r}_n{n}_p{p}.json", threads)
        for c in CODES for p in FEATURES for n in SIZES for r in RHO_W
    ]
    with Pool(jobs) as pool:
        for line in pool.imap_unordered(cell, todo):
            print(line, flush=True)


def report(folder):
    rows = {(r["code"], r["rho_w"], r["n"], r["p"]): r["rejection_rate"]
            for r in (json.loads(p.read_text()) for p in Path(folder).glob("*.json"))}
    print("== Completeness check S3: GCM rejection rates (alpha .05, 10 replicates per cell)")
    for code in CODES:
        print(f"\n   {code} codes" + (" (rejection = false alarm)" if code == "complete" else " (rejection = detection)"))
        print("   p   N     " + "  ".join(f"rho_w {r:<4}" for r in RHO_W))
        for p in FEATURES:
            for n in SIZES:
                print(f"   {p:<3d} {n:<5d} " + "  ".join(
                    f"{rows[(code, r, n, p)]:>9.1f} " if (code, r, n, p) in rows else "       -  " for r in RHO_W))
    size_ok = all(rows.get(("complete", r, n, p), 1.0) <= 0.10 for r in RHO_W for n in SIZES if n >= 1000 for p in FEATURES)
    print(f"\nS3-size (complete codes rejected in at most 10% at N >= 1000, every cell): {'works' if size_ok else 'fails'}")
    power = [rows.get(("incomplete", 0.78, n, p), 0.0) for n in SIZES if n >= 1000 for p in FEATURES]
    print(f"S3-power (incomplete at rho_w .78 rejected in at least 90% at N >= 1000): "
          f"{'works' if min(power) >= 0.9 else 'fails'} ({power})")

    def smallest(n, p):
        hits = [r for r in RHO_W if rows.get(("incomplete", r, n, p), 0.0) >= 0.8]
        return min(hits) if hits else math.inf

    n_part = []
    for p in FEATURES:
        lo, hi = smallest(500, p), smallest(2000, p)
        n_part.append("floor" if lo == min(RHO_W) else "lower" if hi < lo else "not lower")
    testable = [x for x in n_part if x != "floor"]
    n_verdict = ("not testable" if not testable else "works" if all(x == "lower" for x in testable)
                 else "fails" if all(x == "not lower" for x in testable) else "unresolved")
    higher = [smallest(n, 64) > smallest(n, 4) for n in SIZES]
    p_verdict = "works" if sum(higher) >= 2 else "fails" if sum(higher) == 0 else "unresolved"
    print("S3-scaling, smallest rho_w detected in 80%: " + "; ".join(
        f"p {p}: " + ", ".join(f"N {n} {smallest(n, p)}" for n in SIZES) for p in FEATURES))
    print(f"   N part (per p: {dict(zip(FEATURES, n_part))}): {n_verdict}")
    print(f"   p part (higher with p 64 at N {[n for n, h in zip(SIZES, higher) if h]}): {p_verdict}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("grid")
    g.add_argument("out_dir", type=Path)
    g.add_argument("--jobs", type=int, default=3)
    g.add_argument("--threads", type=int, default=2)
    r = sub.add_parser("report")
    r.add_argument("out_dir", type=Path)
    a = p.parse_args()
    if a.command == "grid":
        grid(a.out_dir, a.jobs, a.threads)
    else:
        report(a.out_dir)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    sys.exit(main())
