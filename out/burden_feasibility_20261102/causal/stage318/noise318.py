"""Stage 318, part 2, looked at after the result: what noisy learning costs each code by itself (found minus learned without noise), how far the cost
rule is from either, and what adjusting for one number gives. From the saved parts; group results only; no rule.

  python noise318.py PARTS_WHY PARTS318 PARTS304
"""
import sys

import numpy as np

from check318 import LESION, VENT, ends, middle, read

NAMES = {"E": "regional", "R": "whole-brain"}


def main(why, new, old):
    show = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"

    def rows(s, h, c):
        """{measure: (found, without noise, the rule, one number or None)}, each (seeds, 1001)."""
        saved = read(new if c == "E" else old, f"{'best' if h == 'both' else s}_{h}_{c}")
        with np.load(f"{why}/{s}_{h}_{c}.npz") as d:
            return {m: (saved[m][0], d["clean"][:, :, j], saved[m][1] * saved[m][2][None], d["number"][:, :, j] if "number" in d.files else None)
                    for j, m in enumerate(d["names"].astype(str))}

    print("What noisy learning costs each code: bias as found minus bias learned without noise")
    cost = {}
    for c in "ER":
        b = rows("best", "both", c)
        found, clean, rule = (np.mean([v[i] for v in b.values()], 0) for i in range(3))
        cost[c] = {m: middle(v[0])[0] - middle(v[1])[0] for m, v in b.items()}
        x = np.array(list(cost[c].values()))
        miss = [ends(middle(np.mean([np.abs(v[i] - v[2]) for v in b.values()], 0))) for i in (0, 1)]
        print(f"  mean of {len(b)} measures, both scans, {NAMES[c]:11s} {show(ends(middle(found) - middle(clean)))}, seeds {np.round((found - clean)[:, 0], 3)}, a cost in {(x > 0).sum()} of {len(x)}; "
              f"one measure {x.min():+.3f} to {x.max():+.3f}, SD {x.std():.3f}")
        print(f"      average distance to the cost rule, one measure at a time: as found {show(miss[0])}, without noise {show(miss[1])}")
    print(f"  the regional code pays more in {sum(cost['E'][m] > cost['R'][m] for m in cost['E'])} of {len(cost['E'])} measures")
    for m, name in ((LESION, "lesion load"), (VENT, "right ventricle")):
        for how in ("one", "both", "T1", "FLAIR"):
            for c in "ER":
                v = [rows("two", h, c)[m] for h in (("T1", "FLAIR") if how == "one" else (how,))]
                found, clean, _, number = (sum(x[i] for x in v) / len(v) for i in range(4))
                print(f"  {name}, {how:5s} {NAMES[c]:11s} {show(ends(middle(found) - middle(clean)))}, seeds {np.round((found - clean)[:, 0], 3)}; as found minus adjusting for one number {show(ends(middle(found) - middle(number)))}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
