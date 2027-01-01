"""Known before the rules: how many whole-brain codes trained with the shortcut must be joined to win back what one lost, and does squeezing the joined code to its main patterns keep that? Saved codes, no training.
    python joined2.py read|bias PROCS PART(0|1)"""
import json, sys, time
import score as C
import numpy as np
from joblib import Parallel, delayed
S = C.S; ALL = [n for n in S.RANDOM]; SQUEEZE = (16, 32)


def sets():
    r = np.random.default_rng(308); out = {}
    for k, m in ((2, 6), (3, 6), (5, 4), (10, 2), (19, 1)):
        for i in range(m): out[f"{k}|{i}"] = sorted(r.choice(len(ALL), k, replace=False).tolist())
    p = r.permutation(19); out["10|0"], out["10|1"] = sorted(p[:10].tolist()), sorted(p[9:].tolist()); return out  # the two sets of ten share one code


def joined(ids):
    f = lambda x: (x - x.mean(0)) / x.std(0); v = [S.load(ALL[i])[2] for i in ids]; return {h: np.column_stack([f(c[h]) for c in v]) for h in ("T1", "FLAIR")}


def squeeze(x, k):
    """The joined code's k main patterns, found on the two scans' codes together (no labels), one set per scan."""
    a = np.vstack((x["T1"], x["FLAIR"])); _, _, v = np.linalg.svd(a - a.mean(0), full_matrices=False); return np.column_stack((x["T1"] @ v[:k].T, x["FLAIR"] @ v[:k].T))


def read(key, ids):
    z, own, _ = S.load("fixed10_s66"); y = np.column_stack([own] + [S.score(z, S.SIX, t) for t in S.T]); x = joined(ids); f = lambda r: [r[:7].tolist(), float((1 - r[7:]).mean())]
    return key, {"joined": f(C.reader(np.column_stack((x["T1"], x["FLAIR"])), y, 13)[0]), **{f"squeezed{k}": f(S.reader(squeeze(x, k), y)) for k in SQUEEZE if k < 13 * len(ids)}}


def bias(key, ids, ts):
    z = S.load("fixed10_s66")[0]; x = joined(ids); v = {"joined": np.column_stack((x["T1"], x["FLAIR"])), **{f"squeezed{k}": squeeze(x, k) for k in SQUEEZE if k < 13 * len(ids)}}; return key, {n: [S.error(z, S.SIX, t, c) for t in ts] for n, c in v.items()}


if __name__ == "__main__":
    t0 = time.time(); what, procs, part = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = sets(); ks = [k for i, k in enumerate(D) if i % 2 == part]; par = Parallel(n_jobs=procs, batch_size=1)
    if what == "read": R = dict(par(delayed(read)(k, D[k]) for k in sorted(ks, key=lambda k: -int(k.split("|")[0]))))
    else:
        R = {}
        for k, v in par(delayed(bias)(k, D[k], range(a, a + 25)) for k in ks for a in range(0, 100, 25)):
            for n, e in v.items(): R.setdefault(k, {}).setdefault(n, []).extend(e)
    json.dump(R, open(C.H / f"joined_{what}_{part}.json", "w")); print(f"{what} {part}: {len(R)} sets in {time.time() - t0:.0f} s")
