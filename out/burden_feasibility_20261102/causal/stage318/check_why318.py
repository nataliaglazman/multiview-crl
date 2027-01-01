"""Stage 318, part 2: gate, split and words once more from the saved parts, in plain NumPy and without why318.py or bias304.py. Group results only.

  python check_why318.py RESULT.json PARTS_WHY PARTS318 PARTS304
"""
import json
import sys

import numpy as np

from check318 import LESION, ends, middle, read

WORDS = {1: "MOSTLY NOISY LEARNING", -1: "MOSTLY THE REST", 0: "BOTH, OR UNCLEAR"}


def main(result, why, new, old):
    said, gap, gate = json.load(open(result)), 0.0, [0.0, 0.0]
    show = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"

    def numbers(how, code, names=None):
        """(found, without noise, the rule), each (seeds, 1001): the mean of the named measures, or of all."""
        saved = read(new if code == "E" else old, f"{'two' if how != 'both' else 'best'}_{how}_{code}")
        with np.load(f"{why}/{'two' if how != 'both' else 'best'}_{how}_{code}.npz") as d:
            at = {m: j for j, m in enumerate(d["names"].astype(str))}
            use = sorted(at) if names is None else names
            clean, unread, price = d["clean"], d["unread"], d["price"]
        gate[0] = max(gate[0], *(float(np.abs(unread[:, :, at[m]] - saved[m][1]).max()) for m in use))
        gate[1] = max(gate[1], *(float(np.abs(price[:, at[m]] - saved[m][2]).max()) for m in use))
        rows = [(saved[m][0], clean[:, :, at[m]], saved[m][1] * saved[m][2][None]) for m in use]
        return np.array([sum(r[i] for r in rows) / len(rows) for i in range(3)]), len(use)

    for name in ("mean of the 84 measures, both scans", "lesion load, one scan"):
        x = {}
        for c in "ER":
            if name.startswith("mean"):
                x[c], n = numbers("both", c)
            else:
                (a, n), (b, _) = numbers("T1", c, [LESION]), numbers("FLAIR", c, [LESION])
                x[c] = (a + b) / 2
        found, clean, by_rule = (middle(x["E"][i]) - middle(x["R"][i]) for i in range(3))
        mine = {"found": found, "clean": clean, "rule": by_rule, "shortfall": found - by_rule, "noise": found - clean, "rest": clean - by_rule,
                "noise minus rest": found + by_rule - 2 * clean}
        theirs = said["settings"][name]["delta"]
        gap = max(gap, *(float(np.abs(np.array(ends(v)) - theirs[k]).max()) for k, v in mine.items()))
        d = ends(mine["noise minus rest"])
        pairs = [(x["E"][:, i, 0] - x["R"][:, j, 0]) for i in range(3) for j in range(3)]
        pairs = np.array([p[0] + p[2] - 2 * p[1] for p in pairs])
        print(f"{name} ({n} measure{'s' if n > 1 else ''}): shortfall {show(ends(mine['shortfall']))} = noise {show(ends(mine['noise']))} + rest {show(ends(mine['rest']))}")
        print(f"  noise minus rest {show(d)}, nine seed pairs {pairs.min():+.4f} to {pairs.max():+.4f}: {WORDS[int(d[1] > 0) - int(d[2] < 0)]}")
    print(f"gate: reads within {gate[0]:.1e}, bias with nothing adjusted within {gate[1]:.1e}:", "PASSES" if gate[0] <= 0.002 and gate[1] <= 1e-9 else "FAILS")
    print(f"largest gap to the scorer's own numbers: {gap:.1e}:", "THE SAME" if gap < 1e-9 else "NOT THE SAME")


if __name__ == "__main__":
    main(*sys.argv[1:5])
