"""Stage 262, check R, post hoc (definitions in causal/stage262/NOTES.md "Check R: post-hoc reading without the curves",
written 18 Dec 17:48 after check R's result): P1, ADNI's W_0 per calibration condition; P2, the F, H and S readings
from raw held-out TwoNN per condition, with no world dropped and no stored curve used. Synthetic plus aggregates.

    PYTHONPATH=.:. python posthoc262_raw.py bank.json recal/worlds_*.json > recal/posthoc_raw.txt
"""

import json
import statistics
import sys
from pathlib import Path

import recal262 as R
import analyze_s150 as A150  # noqa: E402  (on the path through recal262)

DIMS = (10, 16, 20, 25, 30, 35)
CONDS = [f"{law}|{sigma}" for law, sigma in R.N.CONDITIONS]


def crossing(xs, ys, target):
    """The x at which ys first reaches target, linear between neighbours; below / above outside."""
    if target < ys[0]:
        return f"below {xs[0]}"
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]):
        if min(y0, y1) <= target <= max(y0, y1) and y1 != y0:
            return x0 + (target - y0) * (x1 - x0) / (y1 - y0)
    return f"above {xs[-1]}"


def med(vals):
    nums = [v for v in vals if isinstance(v, float)]
    return statistics.median(nums) if len(nums) == len(vals) else None


def fmt(v):
    return f"{v:5.2f}" if isinstance(v, float) else str(v)


def main(bank, world_paths):
    res = json.loads(Path(bank).read_text())["codes"]
    held0 = json.loads(R.READ244.read_text())["calibrations"]["held0"]
    adni = {u: {s: res[f"c{u}_s{s}"]["held_out"]["t_m_without"] for s in R.SEEDS} for u in R.CITED}
    print("Stage 262, check R, post hoc (after the result): readings per calibration condition, near-twins removed.\n")
    print("P1, ADNI's W_0 per condition (one stored no-noise curve at a time; seed median per width):")
    p1 = {}
    for c in CONDS:
        per = {}
        for u in R.CITED:
            cal = held0[str(u)]
            per[u] = med([A150.interpolate_dimension(cal["dimensions"], cal["curves"][c], t) or "out"
                          for t in adni[u].values()])
        p1[c] = med(list(per.values()))
        print(f"   {c:14s}: " + " / ".join(fmt(per[u]) for u in R.CITED) + f"   over 128-1,024: {fmt(p1[c])}")
    print(f"   median over conditions: {fmt(med(list(p1.values())))} (R1's W_0 is 24.67, the median of each code's "
          "four inverses)")
    score = json.loads(R.SCORE244.read_text())["codes"]
    old = {u: {s: score[f"2mm_c{u}_s{s}"]["held"]["t_m"] for s in R.SEEDS} for u in R.CITED}
    print("   for comparison, stage 244's values with the near-twins (396 people), same per-condition read:")
    for c in CONDS:
        per = {u: med([A150.interpolate_dimension(held0[str(u)]["dimensions"], held0[str(u)]["curves"][c], t) or "out"
                       for t in old[u].values()]) for u in R.CITED}
        print(f"   {c:14s}: " + " / ".join(fmt(per[u]) for u in R.CITED) + f"   over 128-1,024: {fmt(med(list(per.values())))}")
    print()

    worlds = [{"type": w["type"], "d": w["d"], "cond": f"{w['law']}|{w['sigma']}",
               "t": {u: [s["t_m"] for s in w["widths"][str(u)]["seeds"]] for u in R.CITED}}
              for w in R.N.load(R.SIM244) if w["type"] in R.TYPES]
    for p in world_paths:
        worlds += [{"type": w["type"], "d": w["d"], "cond": f"{w['law']}|{w['sigma']}",
                    "t": {u: w["t_m"][str(u)] for u in R.CITED}} for w in json.loads(Path(p).read_text())["worlds"]]
    print("P2, the D whose worlds read ADNI's raw held-out TwoNN (" + " / ".join(
        f"{statistics.median(adni[u].values()):.2f}" for u in R.CITED) + " at 128 / 512 / 1,024 units), per condition:")
    for kind in R.TYPES:
        per_width = {}
        for u in R.CITED:
            target = statistics.median(adni[u].values())
            by_cond = {}
            for c in CONDS:
                ys = []
                for d in DIMS:
                    sel = [statistics.median(w["t"][u]) for w in worlds
                           if w["type"] == kind and w["d"] == d and w["cond"] == c]
                    assert len(sel) == 5, (kind, d, c, len(sel))
                    ys.append(statistics.median(sel))
                by_cond[c] = crossing(DIMS, ys, target)
            per_width[u] = (by_cond, med(list(by_cond.values())))
        print(f"   {kind}: " + "; ".join(f"{u}: " + " / ".join(fmt(v) for v in bc.values()) + f" -> {fmt(m)}"
                                       for u, (bc, m) in per_width.items()))
        print(f"      {kind} reading over 128-1,024 units: {fmt(med([m for _, m in per_width.values()]))}")
    print("   (per width: the four conditions in the order " + ", ".join(CONDS) + ", then their median)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
