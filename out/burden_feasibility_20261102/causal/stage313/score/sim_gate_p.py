"""Gate P on made-up codes at the real sizes (sim313.py's worlds). Two cases: detail planted in R1 alone; and nothing planted,
but P1's codes made hard to read (60 more things of its own run, three times the code's variance), so that what P1 does hold is
faint. The truth is known, so what gate P says can be checked. Usage: sim_gate_p.py OUT.json [JOBS]"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import sim313 as M
import split311 as X
import split313 as Y

COPIES = (1, .5, .25, .125)


def draw(job):
    case, noise, seed = job
    rng = np.random.default_rng(seed)
    codes = M.make(rng, "both scans .05" if case == "planted" else "nothing", noise)
    if case == "noisy P1":
        for s in X.SEEDS:
            sides = []
            for v in range(2):
                z = np.vstack([codes["P1"][s][i][v] for i in (0, 1)])
                t = rng.standard_normal((len(z), 60)) @ M.mixing(rng, 60, z.shape[1])
                z = z + np.sqrt(3 * X.ss(z) / X.ss(t)) * t
                sides.append(X.standardized(z[:M.N_TRAIN], z[M.N_TRAIN:]))
            codes["P1"][s] = tuple(np.stack([p[i] for p in sides]) for i in (0, 1))
    labels, counts, per = X.fold_labels(M.N_TRAIN), X.resample_counts(M.N_NEW, 200), {}
    for s in X.SEEDS:
        got, _, _ = Y.target(codes, "R1", "P1", s, 0, labels, counts, control=False, copies=COPIES)
        for k, x in got.items():
            per.setdefault(k, {})[(s, 0)] = x
    r = {k: X.over_seeds(x)[0] for k, x in per.items()}
    left = {c: r[f"only_copy_{c}"] / r["only"] for c in COPIES}
    return {"case": case, "noise": noise, "seed": seed, "coarse": r["coarse"], "other": r["other"], "only": r["only"], "left": left, "gate": Y.gate_p(left)}


if __name__ == "__main__":
    jobs = [(c, n, 9000 + 10 * i + k) for i, (c, n) in enumerate((c, n) for c in ("planted", "noisy P1") for n in M.NOISE) for k in range(2)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as pool:
        rows = []
        for r in pool.imap(draw, jobs):
            rows.append(r)
            print(f"{r['case']:9s} noise {r['noise']}: 2 mm {r['coarse']:.3f}, P1 adds {r['other']:.3f}, only {r['only']:.4f}; left with a copy at "
                  + ", ".join(f"{c}: {x:.2f}" for c, x in r["left"].items()) + f"; gate P {r['gate']}", flush=True)
    open(sys.argv[1], "w").write(json.dumps(rows, indent=1))
