"""Scratch (synthetic only): would more subjects let stage 239's curve matching read wider per-box widths?
At the boxes' typical noise ratio (.14), widths 2-16, read against the other family's references only (stage 239's
trust test), for 1x, 2x, 4x and 8x the bank's 1,552 subjects; the GRIDE scales grow with n (powers of 2 up to
256 n / 1552), so each n looks at the same fractions of the sample plus finer ones."""
import json
import sys

import numpy as np
from joblib import Parallel, delayed
from sklearn.neighbors import NearestNeighbors

C = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal"
sys.path[:0] = [C + "/stage239", C + "/stage108", C + "/stage107", C + "/stage221", C + "/..", "/home/ng24/projects/multiview-crl"]
import twonn239 as T

NS = (1552, 3104, 6208, 12416)
WIDTHS = (2, 4, 6, 8, 12, 16)
RATIO = 0.14


def scales(n):
    top = 256 * n // 1552
    return tuple(2 ** i for i in range(int(np.log2(top)) + 1))


def code(cond, d, n, seed):
    parts = cond.split()
    if parts[0] == "sine":
        import twonn_calibration as TC
        return TC.codes(n, [TC.SD] * d, T.UNITS, parts[1], float(parts[2]), RATIO, np.random.default_rng(seed))
    import posthoc221_world as PW
    PW.N_TR = n * T.N_FIT // T.N
    PW.N_HO = n - PW.N_TR
    tr, ho = PW.world(d, float(parts[1]), float(np.sqrt(2 * RATIO / (1 - RATIO))), seed)
    return np.concatenate([tr, ho], axis=1)


def one(cond, d, n, seed):
    x = code(cond, d, n, seed)
    assert x.shape == (2, n, T.UNITS), x.shape
    z = T.scale_views(x.astype(np.float64), n * T.N_FIT // T.N)
    m, e = (z[0] + z[1]) / 2, (z[0] - z[1]) / 2
    sc = scales(n)
    dist, _ = NearestNeighbors(n_neighbors=2 * sc[-1] + 1, algorithm="brute").fit(m).kneighbors(m)
    return {"r": float(np.trace(np.cov(e.T)) / np.trace(np.cov(m.T))), "curve": [T.gride(dist[:, 1:], s) for s in sc]}


def main(out, jobs):
    cs = T.conds()
    tasks = [(role, c, d, n, [2393, ni, ci, d, role == "control", i]) for ni, n in enumerate(NS)
             for ci, c in enumerate(cs) for d in WIDTHS for role, k in (("ref", 3), ("control", 2)) for i in range(k)]
    tasks.sort(key=lambda t: -t[3])  # largest n first
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(one)(t[1], t[2], t[3], t[4]) for t in tasks)
    rows = [{"role": t[0], "cond": t[1], "fam": T.family(t[1]), "k": t[2], "n": t[3], **m} for t, m in zip(tasks, res)]
    json.dump(rows, open(out, "w"))
    report(rows)


def report(rows):
    for n in NS:
        refs = {}
        for r in rows:
            if r["role"] == "ref" and r["n"] == n:
                refs.setdefault((r["fam"], r["cond"], r["k"]), []).append(np.log(r["curve"]))
        refs = {key: np.mean(v, 0) for key, v in refs.items()}
        line = []
        for d in WIDTHS:
            out = {}
            for fam in ("sine", "tanh"):
                hits = []
                for r in rows:
                    if r["role"] == "control" and r["n"] == n and r["fam"] == fam and r["k"] == d:
                        p = np.log(r["curve"])
                        best = min((float(np.mean((p - v) ** 2)), key[2]) for key, v in refs.items() if key[0] != fam)
                        hits.append(T.recovered(d, best[1]))
                out[fam] = np.mean(hits)
            line.append(f"{d}: {out['sine']:.2f}/{out['tanh']:.2f}")
        mr = np.median([r["r"] for r in rows if r["n"] == n])
        print(f"n {n:5d} (scales to {scales(n)[-1]}, measured r {mr:.3f}) recovered against the other family "
              f"(sine/tanh): " + "  ".join(line), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(json.load(open(sys.argv[2])))
    else:
        main(sys.argv[1], int(sys.argv[2]))
