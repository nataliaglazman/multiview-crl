"""Stage 318, after the result (described only, no rule): the regional code reads lesion load better, so the cost rule (bias = price x unread share)
says it should leave less bias. How much less, and how much less does it leave? From the saved parts, group results only.

  python gap318.py PARTS318 PARTS304
"""
import sys

import numpy as np

from check318 import LESION, VENT, ends, middle, read


def main(new, old):
    show = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    get = lambda c, how: read(new if c == "E" else old, how + "_" + c)

    def line(name, e, r):
        """e, r: (bias, unread, price), each (seeds, resamples) but price (resamples,)."""
        found = middle(e[0]) - middle(r[0])
        says = middle(e[2] * e[1]) - middle(r[2] * r[1])
        print(f"{name:34s} R2 {1 - middle(e[1])[0]:.3f} against {1 - middle(r[1])[0]:.3f}; the rule says {show(ends(says))}, found {show(ends(found))}, found minus rule {show(ends(found - says))}")

    codes = {"R": "whole-brain", "A": "autoencoder"}
    for c, what in codes.items():
        print("regional minus", what)
        both, other = get("E", "best_both"), get(c, "best_both")
        one = {x: [get(x, f"two_{v}") for v in ("T1", "FLAIR")] for x in ("E", c)}
        for m, name in ((LESION, "lesion load"), (VENT, "right ventricle")):
            line(f"  {name}, both scans", both[m], other[m])
            mean = {x: tuple(np.mean([d[m][i] for d in one[x]], axis=0) for i in range(3)) for x in one}
            line(f"  {name}, one scan", mean["E"], mean[c])
            for v, e, r in zip(("T1", "FLAIR"), one["E"], one[c]):
                line(f"  {name}, {v}", e[m], r[m])
        e, r = both, other
        every = lambda d: tuple(np.mean([d[m][i] * (d[m][2] if i == 1 else 1) for m in sorted(d)], axis=0) for i in range(2))
        (be, ue), (br, ur) = every(e), every(r)  # the mean over the 84 measures of the bias, and of price x unread
        found, says = middle(be) - middle(br), middle(ue) - middle(ur)
        print(f"  mean of the 84 measures, both scans: the rule says {show(ends(says))}, found {show(ends(found))}, found minus rule {show(ends(found - says))}")
        d = np.array([[middle(e[m][0])[0] - middle(r[m][0])[0], e[m][2][0] * (middle(e[m][1])[0] - middle(r[m][1])[0])] for m in sorted(e)])
        print(f"  over the 84 measures: found against rule, correlation {np.corrcoef(d.T)[0, 1]:.2f}, slope of found on rule {np.polyfit(d[:, 1], d[:, 0], 1)[0]:.2f}")
    for c, p in (("E", new), ("R", old), ("A", old)):
        d = read(p, f"best_both_{c}")
        over = middle(np.stack([d[m][0] - d[m][2] * d[m][1] for m in sorted(d)], -1).mean(2))
        print({"E": "regional", "R": "whole-brain", "A": "autoencoder"}[c], "bias minus the rule, mean of the 84 measures", show(ends(over)))


if __name__ == "__main__":
    main(*sys.argv[1:3])
