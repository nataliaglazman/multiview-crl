"""Scratch (stage 239 redesign, synthetic only): can a GRIDE profile over scales, matched to reference profiles of
known width, place codes in width bins when the test code's generator is not among the references?"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed
from sklearn.neighbors import NearestNeighbors

C = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal"
sys.path[:0] = [C + "/stage239", C + "/stage108", C + "/stage107", C + "/stage221", C + "/..", "/home/ng24/projects/multiview-crl"]
import twonn239 as T

SC = (1, 2, 4, 8, 16, 32, 64, 128, 256)
WIDTHS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
RATIOS = (0.01, 0.04, 0.1)
CONDS = [("in", c) for c in T.conds()] + [("out", v) for v in (1.0, 2.0, 4.0)]
BINS = ((1,), (2, 3), (4, 5, 6), (8, 10, 12, 16))


def prof(x):
    fit = x[:, :T.N_FIT]
    mu = fit.mean(1, keepdims=True)
    sd = np.sqrt(((fit - mu) ** 2).sum(2).mean(1))[:, None, None]
    z = (x - mu) / sd
    m, e = (z[0] + z[1]) / 2, (z[0] - z[1]) / 2
    r = float(np.trace(np.cov(e.T)) / np.trace(np.cov(m.T)))
    dist, _ = NearestNeighbors(n_neighbors=2 * SC[-1] + 1).fit(m).kneighbors(m)
    return r, [T.gride(dist[:, 1:], s) for s in SC]


def one(fam, cond, k, ratio, seed):
    x = T.in_family(k, cond, ratio, seed) if fam == "in" else T.out_of_family(k, cond, ratio, seed)
    return prof(x)


def bin_of(k):
    return next(i for i, b in enumerate(BINS) if k in b)


def main(out, jobs):
    tasks = [(role, fam, cond, k, ratio, [2391, ri, ci, k, role == "test", i])
             for ri, ratio in enumerate(RATIOS) for ci, (fam, cond) in enumerate(CONDS) for k in WIDTHS
             for role, n in (("ref", 3), ("test", 2)) for i in range(n)]
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(one)(t[1], t[2], t[3], t[4], t[5]) for t in tasks)
    rows = [{"role": t[0], "fam": t[1], "cond": str(t[2]), "k": t[3], "ratio": t[4], "r": r, "prof": p}
            for t, (r, p) in zip(tasks, res)]
    json.dump(rows, open(out, "w"))
    report(rows)


def report(rows):
    for lo, name in ((0, "all scales"), (SC.index(16), "scales >= 16")):
        print(f"===== classifier: nearest mean reference log-profile, {name}")
        for ratio in RATIOS:
            refs = {}
            for r in rows:
                if r["role"] == "ref" and r["ratio"] == ratio:
                    refs.setdefault((r["fam"], r["cond"], r["k"]), []).append(np.log(r["prof"][lo:]))
            refs = {key: np.mean(v, 0) for key, v in refs.items()}
            for test_fam, ref_fams in (("in", ("in", "out")), ("out", ("in", "out")), ("in", ("out",)),
                                       ("out", ("in",))):
                hits, near, line = [], [], []
                for k in WIDTHS:
                    ks = []
                    for r in rows:
                        if r["role"] != "test" or r["ratio"] != ratio or r["fam"] != test_fam or r["k"] != k:
                            continue
                        p = np.log(r["prof"][lo:])
                        best = min((float(np.mean((p - v) ** 2)), key[2]) for key, v in refs.items() if key[0] in ref_fams)
                        ks.append(best[1])
                    share = np.mean([bin_of(x) == bin_of(k) for x in ks])
                    line.append(f"{k}:{share:.2f}({np.median(ks):g})")
                    hits.append(share)
                refs_name = "both" if len(ref_fams) == 2 else ref_fams[0]
                mean_r = np.mean([r["r"] for r in rows if r["ratio"] == ratio and r["fam"] == test_fam])
                print(f"r {ratio:.2f} (measured {mean_r:.3f}) test {test_fam:3s} refs {refs_name:4s} | bin recall per k "
                      f"(median k-hat): " + " ".join(line), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(json.load(open(sys.argv[2])))
    else:
        main(sys.argv[1], int(sys.argv[2]))
