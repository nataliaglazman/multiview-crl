"""Stage 323, part 3: gate, control and words once more from the saved parts, in plain NumPy and without one323.py, codes323.py or ways323.py.

  python check323c.py RESULT.json PARTS PARTS1 PARTS2
"""
import json
import sys

import numpy as np

from check318 import LESION, ends, middle
from check323 import load

GENTLE, SCANS, ALL = 2, ("T1", "FLAIR"), ("A", "X", "R", "E", "W", "Wraw", "P", "Praw")


def main(result, parts, parts1, parts2):
    said, gap, gate = json.load(open(result)), 0.0, [0.0, 0.0]
    show = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    file = lambda s, c: f"{s}_{c}_0" if c in "RE" else f"{s}_{c}"
    new = {(h, c): load(parts, file(f"best_{h}", c)) for h in SCANS for c in ALL}
    old = lambda s, c: load(parts1 if c in "RE" else parts2, file(s, c))
    both = {c: old("best_both", c) for c in ALL if c != "X"}
    names = sorted(both["W"])
    for (h, c), rows in new.items():
        assert sorted(rows) == names
        gate[1] = max(gate[1], max(float(np.abs(rows[m][2] - both["W"][m][2]).max()) for m in names))
        if c != "X":
            for m, v in old(f"two_{h}", c).items():
                gate[0] = max(gate[0], float(np.abs(rows[m][0] - v[0]).max()), float(np.abs(rows[m][1] - v[1]).max()))
    print(f"gate: one-scan numbers within {gate[0]:.1e}, nothing adjusted within {gate[1]:.1e}:", "PASSES" if gate[0] <= 0.002 and gate[1] <= 1e-9 else "FAILS")
    mean = lambda rows, way, skip=None: sum(rows[m][0][:, way] for m in names if m != skip) / (len(names) - (skip is not None))
    one = lambda c, way, skip=None: (mean(new["T1", c], way, skip) + mean(new["FLAIR", c], way, skip)) / 2
    for h in SCANS:
        price, blind = sum(new[h, "X"][m][2][0] for m in names) / len(names), middle(mean(new[h, "X"], GENTLE))[0]
        gap = max(gap, abs(blind - said["control"][h]["a tenth"]), abs(price - said["control"][h]["nothing adjusted"]))
        print(f"control, {h} alone: {blind:.4f} against {price:.4f} with nothing adjusted:", "PASSES" if abs(blind - price) <= 0.02 else "FAILS")
    for n, versions, d in (("1", ["A"], "R"), ("2", ["W", "Wraw"], "R"), ("3", ["P", "Praw"], "E")):
        for k, pick in (("one scan", lambda c: one(c, GENTLE)), ("T1 alone", lambda c: mean(new["T1", c], GENTLE)), ("FLAIR alone", lambda c: mean(new["FLAIR", c], GENTLE)), ("without lesion load", lambda c: one(c, GENTLE, LESION))):
            c = sorted(versions, key=lambda x: middle(pick(x))[0])[0]
            p, q, theirs = pick(c), pick(d), said["pairs"][f"{n}; {k}; a tenth"]
            v, pairs = ends(middle(p) - middle(q)), (p[:, None, 0] - q[None, :, 0]).ravel()
            assert theirs["code"] == c
            gap = max(gap, float(np.abs(np.array([*v, *pairs]) - np.array([*theirs["delta"], *theirs["pairs"]])).max()))
            word = "MORE BIAS" if v[0] >= 0.02 and v[1] > 0 and pairs.min() > 0 else "LESS BIAS" if v[0] <= -0.02 and v[2] < 0 and pairs.max() < 0 else "NO CLEAR DIFFERENCE"
            print(f"pair {n} ({c}), {k}: {middle(p)[0]:.4f} against {middle(q)[0]:.4f}, {show(v)}, pairs {pairs.min():+.4f} to {pairs.max():+.4f}: {word}")
    for c in both:
        v = ends(middle(one(c, GENTLE)) - middle(mean(both[c], GENTLE)))
        gap = max(gap, float(np.abs(np.array(v) - np.array(said["codes"][c]["a tenth"]["missing scan"])).max()))
        print(f"what a missing scan costs {c}: {show(v)}")
    print(f"largest gap to the scorer's own numbers: {gap:.1e}:", "THE SAME" if gap < 1e-9 else "NOT THE SAME")
    return gap


if __name__ == "__main__":
    main(*sys.argv[1:5])
