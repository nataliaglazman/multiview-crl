"""Stage 326: a picture of how late sulcal width is learned when it is fainter, and of the tiny spot, which is not learned.

    python causal/stage326/draw_late326.py         -> course/late.png and course/late.csv, from the stored reads (late326.py); nothing is read anew

Left: the reads by training step. Right: the same lines with the steps multiplied by the strength squared. Each line is the median of five codes
(seeds 16-20), the band their lowest and highest. The spot: the runs at 20%, over their 50,000 steps."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import late326 as L  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2, RULE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
SHADE = {100: "#0e3d7e", 40: "#1b64be", 20: "#338ced", 10: "#84b9f3"}  # stronger = darker
SPOT = "#f47230"
TITLE = "The fainter the feature, the later it is learned. At 10% strength, not in 50,000 steps"


def spot(dose):
    out = {s: {} for s in L.SEEDS}
    for key, views in json.loads((HERE / "pilot" / str(dose) / "reads.json").read_text()).items():
        seed, _, step = key.partition(" @")
        out[int(seed[1:])][int(step)] = min(v[3] for v in views)  # brain, ventricle, burden, spot, ...
    return out


def line(ax, by_seed, color, scale=1.0, dash="-"):
    """Median and range against step x scale; returns the last point and the rows for the table. An R2 below zero is drawn at zero."""
    mid = L.median_curve(by_seed)
    steps = np.array(list(mid))
    low, high = ([f(c[k] for c in by_seed.values()) for k in steps] for f in (min, max))
    ax.fill_between(steps * scale, np.maximum(low, 0), np.maximum(high, 0), color=color, alpha=0.12, lw=0, zorder=2)
    shown = np.maximum(list(mid.values()), 0)
    ax.plot(steps * scale, shown, color=color, lw=2, ls=dash, solid_capstyle="round", solid_joinstyle="round", dash_capstyle="butt", zorder=4)
    ax.plot(steps[-1] * scale, shown[-1], "o", ms=7, mfc=color, mec=SURFACE, mew=1.5, zorder=5, clip_on=False)
    return steps[-1] * scale, shown[-1], [[k, f"{mid[k]:.3f}", f"{a:.3f}", f"{b:.3f}"] for k, a, b in zip(steps.tolist(), low, high)]


def frame(ax, last, ticks, xlabel):
    ax.axhline(L.HELD, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=3)
    ax.set_xlim(0, last)
    ax.set_ylim(0, 0.95)
    ax.set_xticks(ticks, [f"{k:,}" for k in ticks])
    ax.set_yticks(np.arange(0, 0.81, 0.2), [f"{v:.1f}" for v in np.arange(0, 0.81, 0.2)])
    ax.grid(axis="y", color=RULE, lw=0.6, zorder=0)
    ax.tick_params(length=0, labelsize=10, labelcolor=INK2, pad=8)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10.5, labelpad=8)


def main():
    doses = {d: L.curves(d) for d in SHADE}
    doses = {d: c for d, c in doses.items() if all(len(x) > 1 for x in c.values())}
    fig = plt.figure(figsize=(13.2, 5.6), dpi=200, facecolor=SURFACE)
    left, right = fig.add_axes([0.05, 0.13, 0.435, 0.63], facecolor=SURFACE), fig.add_axes([0.655, 0.13, 0.325, 0.63], facecolor=SURFACE)
    rows, ends = [], []
    for d, c in doses.items():
        x, y, table = line(left, c, SHADE[d])
        ends.append((f"{d}% strength", x, y))
        rows += [[f"sulcal width at {d}%", *r] for r in table]
        line(right, c, SHADE[d], scale=(d / 100) ** 2)
    x, y, table = line(left, spot(20), SPOT, dash=(0, (5, 5)))  # dashed, because the line at 10% lies under it
    ends.append(("the tiny spot", x, y))
    rows += [["the tiny spot", *r] for r in table]
    frame(left, 50000, range(0, 50001, 10000), "Training steps")
    frame(right, 4000, range(0, 4001, 1000), "Training steps × strength squared")
    left.text(49700, L.HELD - 0.014, "counts as learned (0.40)", color=INK2, fontsize=9.5, va="top", ha="right")
    close = [e for e in ends if e[1] == 50000 and e[2] < 0.06]  # two labels near zero at the right edge: one above the other
    for name, x, y in ends:
        shift = 0.055 if y < 0.06 and (x < 50000 or (len(close) > 1 and name != "the tiny spot")) else 0.0
        left.annotate(name, (x, y), xytext=(x + 900, y + shift), color=INK, fontsize=10.5, va="center", annotation_clip=False)
    if len(doses) == 4:
        right.annotate("10%: should have\nbegun to rise by here", (500, 0), xytext=(1330, 0.075), color=INK, fontsize=9.5, va="center", arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8, "shrinkB": 5})
    fig.text(0.02, 0.945, TITLE, color=INK, fontsize=15, weight="bold", va="center")
    fig.text(0.02, 0.89, "How well the whole-brain code shows sulcal width at four strengths (R², worse of T1 and FLAIR). Median of five networks; bands: lowest and highest.",
             color=INK2, fontsize=10, va="center")
    fig.text(0.02, 0.815, "Down to 20%, half as strong takes four times as long", color=INK, fontsize=11.5, weight="bold", va="center")
    fig.text(0.625, 0.815, "Down to 20% the lines fall on one another", color=INK, fontsize=11.5, weight="bold", va="center")
    out = HERE / "course" / "late.png"
    fig.savefig(out, facecolor=SURFACE)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([["feature", "training step", "median R2", "lowest of five", "highest of five"], *rows])
    print(out)


if __name__ == "__main__":
    main()
