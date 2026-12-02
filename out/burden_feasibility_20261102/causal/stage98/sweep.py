"""Stage 98 (HANDOFF.md section 6): the hold rule at thresholds .20 to .60, by its ridge readout and by stage 96's
kernel readout, on codes already scored. A description, not a test: the values were read before.

    python causal/stage98/sweep.py A.json [A.json ...]   # nonlinear_complete.py measure outputs; labels name groups
"""

import json
import sys

import numpy as np

THRESHOLDS = np.round(np.arange(0.20, 0.601, 0.05), 2)
GROUPS = [("w10", "10-unit codes, main bank"), ("th", "trained at 8 units, held at .40"),
          ("tf", "trained at 8 units, failed at .40"), ("cm", "charts at |C| = 7, main bank"),
          ("cq87", "charts at |C| = 8, quarter bank (87)"), ("cq92", "charts at |C| = 8, quarter bank (92)"),
          ("cpm", "charts at |C| + 1 = 8, main bank"), ("cpq", "charts at |C| + 1 = 9, quarter bank"),
          ("c6", "6-unit charts, quarter bank"), ("cm4", "7-unit chart of a failing parent")]


def margin(row, kind):
    """The threshold at which the code stops holding: its smallest value over both measures and both views."""
    return min(min(row[v][kind]) for v in ("T1", "FLAIR"))


def main(paths):
    rows = {}
    for path in paths:
        rows.update(json.load(open(path)))
    print("Codes holding at each threshold (both measures >= t in both views): ridge / kernel")
    print(f"{'group':40s} {'n':>3s} " + " ".join(f"{t:>9.2f}" for t in THRESHOLDS) + "   band within 1 of .40 (ridge; kernel)")
    for prefix, title in GROUPS:
        group = [r for label, r in rows.items() if label.split("_s")[0] == prefix]
        if not group:
            continue
        counts = {kind: [sum(margin(r, kind) >= t for r in group) for t in THRESHOLDS] for kind in ("linear", "kernel")}
        bands = []
        for kind in ("linear", "kernel"):
            at40 = counts[kind][list(THRESHOLDS).index(0.40)]
            ok = [t for t, c in zip(THRESHOLDS, counts[kind]) if abs(c - at40) <= 1]
            lo = hi = 0.40
            while round(lo - 0.05, 2) in ok:
                lo = round(lo - 0.05, 2)
            while round(hi + 0.05, 2) in ok:
                hi = round(hi + 0.05, 2)
            bands.append(f"{lo:.2f}-{hi:.2f}")
        cells = " ".join(f"{a:>4d}/{b:<4d}" for a, b in zip(counts["linear"], counts["kernel"]))
        print(f"{title:40s} {len(group):3d} {cells}   {bands[0]}; {bands[1]}")


if __name__ == "__main__":
    main(sys.argv[1:])
