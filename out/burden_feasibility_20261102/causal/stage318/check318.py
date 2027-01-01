"""Stage 318: rule A, B and C once more from the saved parts, in plain NumPy and without bias304.py or bias318.py. Group results only.

  python check318.py RESULT.json PARTS318 PARTS304
"""
import json
import sys
from glob import glob

import numpy as np

LESION, VENT, UCD = "ST128SV", "ST96SV", "wmh_ucd"


def read(folder, stem):
    """Every measure of one set, scan and code: {measure: (bias (seeds, 1001), unread, price (1001,))}."""
    out = {}
    for f in sorted(glob(f"{folder}/{stem}_*of*.npz")):
        with np.load(f) as d:
            for j, m in enumerate(d["names"].astype(str)):
                assert m not in out and d["bias"].shape[1] == 1001
                out[m] = d["bias"][:, :, j], d["unread"][:, :, j], d["price"][:, j]
    assert out, stem
    return out


def ends(x):
    return [x[0], *np.quantile(x[1:], [0.025, 0.975])]


def middle(x):
    return np.sort(x, axis=0)[x.shape[0] // 2]  # of three seeds


def main(result, new, old):
    said, gap = json.loads(open(result).read()), 0.0
    show = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"

    def same(mine, theirs):
        nonlocal gap
        gap = max(gap, float(np.max(np.abs(np.array(mine) - np.array(theirs)))))

    E, R, A = read(new, "best_both_E"), read(old, "best_both_R"), read(old, "best_both_A")
    assert list(sorted(E)) == list(sorted(R)) == list(sorted(A)) and len(E) == 84
    print("same studies and people: largest gap between the two sides' bias with nothing adjusted", max(float(np.abs(E[m][2] - R[m][2]).max()) for m in E))
    one = {}
    for c, d in (("E", new), ("R", old), ("A", old)):
        t, f = read(d, f"two_T1_{c}"), read(d, f"two_FLAIR_{c}")
        one[c] = {m: (t[m][0] + f[m][0]) / 2 for m in (LESION, VENT)}
    for m, name in ((LESION, "lesion load"), (VENT, "right ventricle")):
        for how, e, r in (("both", E[m][0], R[m][0]), ("one", one["E"][m], one["R"][m])):
            d, pairs = ends(middle(e) - middle(r)), (e[:, None, 0] - r[None, :, 0]).ravel()
            same(d, said["between"][f"{how} {m} R"]["delta"])
            same(sorted(pairs), sorted(said["between"][f"{how} {m} R"]["pairs"]))
            word = "LESS" if d[0] <= -0.06 and d[2] < 0 and pairs.max() < 0 else "MORE" if d[0] >= 0.06 and d[1] > 0 and pairs.min() > 0 else "NO CLEAR DIFFERENCE"
            print(f"{name}, {how}: regional {show(ends(middle(e)))}, whole-brain {show(ends(middle(r)))}, difference {show(d)}, pairs {pairs.min():+.4f} to {pairs.max():+.4f}: {word}")
    b, u, p = (np.stack([E[m][i] for m in sorted(E)], -1) for i in (0, 1, 2))
    miss = ends(middle(np.abs(b - p * u).mean(2)))
    same(miss, said["miss"])
    print("average miss of the cost rule over 84 measures", show(miss))
    mean = {c: middle(np.stack([X[m][0] for m in sorted(E)], -1).mean(2)) for c, X in (("E", E), ("R", R), ("A", A))}
    for c in "RA":
        d = ends(mean["E"] - mean[c])
        same(d, said["average"][c]["delta"])
        lower = sum(middle(E[m][0])[0] < middle((R if c == "R" else A)[m][0])[0] for m in E)
        print(f"average bias over 84 measures: regional {mean['E'][0]:.4f}, {c} {mean[c][0]:.4f}, difference {show(d)}, lower in {lower}")
    x, y = read(new, "ucd_both_E")[UCD][0], read(old, "ucd_both_R")[UCD][0]
    d = ends(middle(x) - middle(y))
    same(d, said["between"][f"both {UCD} R"]["delta"])
    print("UC Davis lesion volume: regional minus whole-brain", show(d))
    print(f"largest gap to the scorer's own numbers: {gap:.1e}:", "THE SAME" if gap < 1e-9 else "NOT THE SAME")


if __name__ == "__main__":
    main(*sys.argv[1:4])
