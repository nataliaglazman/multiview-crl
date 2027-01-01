"""check329.py's recount of the saved estimates in independent pieces, run at the same time: one code and one study each.
The penalties of ADNI's way are chosen once and used for both the usual and the gentler numbers (check329.py chooses them twice).

  python check329_pieces.py RESULT.json PROCS       (with run329.sh's PYTHONPATH)
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import check329 as C
import gentle329 as G
import score260

GRID = score260.GRIDS["wide"]


def start():
    G.NOW["people"] = G.people()


def adni(m, x, grid):
    """check329.adni with both answers at once: (usual, a tenth)."""
    n = len(m.outcome)
    targets = np.column_stack((m.treatment, m.covariates, m.outcome)).astype(float)
    left = {True: targets.copy(), False: targets.copy()}
    for held in np.array_split(np.random.default_rng(141).permutation(n), 5):
        fit = np.setdiff1d(np.arange(n), held)
        p, q = C.scaled(x[fit], x[held])
        p, q = C.scaled(p, q)
        t, k = targets[fit], len(fit)
        centre = np.eye(k) - 1 / k

        def line(penalty, y):
            hat = 1 / k + centre @ p @ np.linalg.solve(p.T @ p + penalty * np.eye(p.shape[1]), p.T @ centre)
            rest = y - hat @ y
            return ((rest / (1 - np.diag(hat))) ** 2).sum(), rest

        first = [min(grid["ridge"], key=lambda c: line(c, t[:, j])[0]) for j in range(targets.shape[1])]
        rest = np.column_stack([line(first[j], t[:, j])[1] for j in range(targets.shape[1])])
        best = [(np.inf, None, None)] * targets.shape[1]
        for g in grid["gammas"]:
            gram = C.rbf(p, p, g / p.shape[1])
            for c in grid["alphas"]:  # one kernel and penalty for all five targets at once: leaving each person out, the long way
                hat = gram @ np.linalg.inv(gram + c * np.eye(k))
                miss = (((rest - hat @ rest) / (1 - np.diag(hat))[:, None]) ** 2).sum(0)
                best = [(v, g, c) if v < b[0] else b for v, b in zip(miss, best)]
        chosen = [(f, *b[1:]) for f, b in zip(first, best)]
        for usual, out in left.items():
            for j in range(targets.shape[1]):
                f, g, c = chosen[j] if usual else (chosen[-1][0] / 10, chosen[-1][1], chosen[-1][2] / 10)
                y = t[:, j]
                b = np.linalg.solve(p.T @ p + f * np.eye(p.shape[1]), p.T @ (y - y.mean()))
                r = y - y.mean() - p @ b
                out[held, j] -= y.mean() + q @ b + C.rbf(q, p, g / p.shape[1]) @ np.linalg.solve(C.rbf(p, p, g / p.shape[1]) + c * np.eye(k), r)
    return [float(np.linalg.lstsq(np.column_stack((l[:, :4], np.ones(n))), l[:, 4], rcond=None)[0][0] - m.ate) for l in left.values()]


def piece(job):
    kind, t = job
    began = time.time()
    m, x = G.draw(np.arange(len(G.NOW["people"][0])), (0, 1))[t], G.views(kind, 70)["both"]
    return job, dict(zip(("paper 1", "paper 0.1", "ADNI as now", "ADNI a tenth"), (float(C.paper(m, x, 1)), float(C.paper(m, x, .1)), *adni(m, x, GRID)))), time.time() - began


if __name__ == "__main__":
    d, worst, seen = json.load(open(sys.argv[1])), 0.0, 0
    with Pool(int(sys.argv[2]), start) as pool:
        for (kind, t), mine, took in pool.imap_unordered(piece, [(k, t) for k in ("contrastive", "autoencoder") for t in (0, 1)], chunksize=1):
            for name, value in mine.items():
                far = abs(value - d["errors"][f"{kind}; both; 1000; {name}"]["70"][t])
                worst, seen = max(worst, far), seen + 1
                print(f"{kind} 70, study {t}, {name}: {value:+.6f}, apart {far:.1e} ({took:.0f} s)", flush=True)
    print(f"{seen} estimates; largest distance {worst:.1e}:", "THE SAME" if seen == 16 and worst < 2e-3 else "NOT THE SAME", flush=True)
