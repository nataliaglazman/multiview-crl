"""Stage 323, part 2: gate, control and words once more from the saved parts, in plain NumPy and without codes323.py, ways323.py or bias304.py.

  python check323b.py RESULT.json PARTS PARTS1 PARTS304
"""
import json
import sys

import numpy as np

from check318 import LESION, ends, middle, read
from check323 import load

NOW, GENTLE = 0, 2


def main(result, parts, parts1, old):
    said, gap, gate = json.load(open(result)), 0.0, [0.0, 0.0, 0.0]
    show = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    G = {(s, c): load(parts, f"{s}_{c}") for s in ("best_both", "two_T1", "two_FLAIR") for c in ("A", "W", "P", "Wraw", "Praw", "image")}
    G["best_both", "X"] = load(parts, "best_both_X")
    G.update({(s, c): load(parts1, f"{s}_{c}_0") for s in ("best_both", "two_T1", "two_FLAIR") for c in "RE"})
    for (s, c), rows in G.items():
        first = read(old, f"{s}_A")
        assert sorted(first) == sorted(rows)
        gate[2] = max(gate[2], max(float(np.abs(rows[m][2] - first[m][2]).max()) for m in rows))
        if c in ("A", "image"):
            saved = read(old, f"{s}_{c}")
            gate[0] = max(gate[0], max(float(np.abs(rows[m][1] - saved[m][1]).max()) for m in rows))
            gate[1] = max(gate[1], max(float(np.abs(rows[m][0][:, NOW] - saved[m][0]).max()) for m in rows))
    print(f"gate: reads within {gate[0]:.1e}, bias as now within {gate[1]:.1e}, nothing adjusted within {gate[2]:.1e}:", "PASSES" if gate[0] <= 0.002 and gate[1] <= 0.002 and gate[2] <= 1e-9 else "FAILS")
    names = sorted(G["best_both", "A"])
    mean = lambda c, way: sum(G["best_both", c][m][0][:, way] for m in names) / len(names)
    price, blind = sum(G["best_both", "X"][m][2][0] for m in names) / len(names), middle(mean("X", GENTLE))[0]
    print(f"control: {blind:.4f} against {price:.4f} with nothing adjusted:", "PASSES" if abs(blind - price) <= 0.02 else "FAILS")
    gap = max(abs(blind - said["control"]["a tenth"]), abs(price - said["control"]["nothing adjusted"]))
    for n, versions, d in (("1", ["A"], "R"), ("2", ["W", "Wraw"], "R"), ("3", ["P", "Praw"], "E")):
        for way, label in ((GENTLE, "a tenth"), (NOW, "as now")):
            pick = {"lesion load, one scan": lambda x: (G["two_T1", x][LESION][0] + G["two_FLAIR", x][LESION][0])[:, way] / 2, "lesion load, both scans": lambda x: G["best_both", x][LESION][0][:, way],
                    "84 measures, both scans": lambda x: mean(x, way)}
            for k, line in (("lesion load, one scan", 0.06), ("lesion load, both scans", 0.06), ("84 measures, both scans", 0.02)):
                c = sorted(versions, key=lambda x: middle(pick[k](x))[0])[0]  # plain components: whichever scaling leaves less bias
                p, q = pick[k](c), pick[k](d)
                v, pairs = ends(middle(p) - middle(q)), (p[:, None, 0] - q[None, :, 0]).ravel()
                theirs = said["pairs"][f"{n}; {k}; {label}"]
                assert theirs["code"] == c
                gap = max(gap, float(np.abs(np.array([*v, *pairs]) - np.array([*theirs["delta"], *theirs["pairs"]])).max()))
                word = "MORE BIAS" if v[0] >= line and v[1] > 0 and pairs.min() > 0 else "LESS BIAS" if v[0] <= -line and v[2] < 0 and pairs.max() < 0 else "NO CLEAR DIFFERENCE"
                if way == GENTLE:
                    print(f"pair {n} ({c}), {k}: {middle(p)[0]:.4f} against {middle(q)[0]:.4f}, {show(v)}, pairs {pairs.min():+.4f} to {pairs.max():+.4f}: {word}")
    for c in "WP":
        r = [1 - middle(sum(G["best_both", x][m][1] for m in names) / len(names)) for x in (c, c + "raw")]
        gap = max(gap, float(np.abs(np.array(ends(r[0] - r[1])) - np.array(said["stage 317"][c]["gain"])).max()))
        print(f"stage 317's {c}: reads {r[1][0]:.4f} as stored, {r[0][0]:.4f} in natural proportions, {show(ends(r[0] - r[1]))}")
    print(f"largest gap to the scorer's own numbers: {gap:.1e}:", "THE SAME" if gap < 1e-9 else "NOT THE SAME")
    return gap


if __name__ == "__main__":
    main(*sys.argv[1:5])
