"""Stage 326: a picture of the first part. The tiny spot by training step in the two regions that contain it, with both kinds of batches, and in the
whole-brain codes (same seeds, 6-10, both kinds of batches in one line).

    python causal/stage326/draw_first326.py         -> course/first.png and course/first.csv, from course/first_course.json; nothing is read anew

Each line is the median of five codes (whole brain: ten), the band their lowest and highest. An R2 below zero is drawn at zero."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2, RULE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
STEPS, SEEDS, SPOT, HELD = (10000, 20000, 30000, 40000, 50000), range(6, 11), 3, 0.40
ARMS = [  # labels in the reads, name on the picture, colour, dashes, height of the name
    (("pair alike",), "Two regions,\nlook-alike batches", "#f47230", "-", None),
    (("pair random",), "Two regions, random batches", "#338ced", "-", 0.052),
    (("whole alike", "whole random"), "Whole brain, either kind of batches", "#8a8a8a", (0, (5, 5)), 0.0),
]


def main():
    reads = json.loads((HERE / "course" / "first_course.json").read_text())
    fig = plt.figure(figsize=(10.4, 5.6), dpi=200, facecolor=SURFACE)
    ax = fig.add_axes([0.065, 0.13, 0.62, 0.64], facecolor=SURFACE)
    rows = []
    for keys, name, color, dash, height in ARMS:
        x = np.array([[min(v[SPOT] for v in reads[f"{key} s{s} @{k}"]) for k in STEPS] for key in keys for s in SEEDS])
        rows += [[name.replace("\n", " "), len(x), k, *(f"{v:.3f}" for v in (np.median(c), c.min(), c.max()))] for k, c in zip(STEPS, x.T)]
        x, at = np.hstack([np.zeros((len(x), 1)), np.maximum(x, 0)]), np.array([0, *STEPS])  # untrained codes read at most .03
        ax.fill_between(at, x.min(0), x.max(0), color=color, alpha=0.14, lw=0, zorder=2)
        ax.plot(at, np.median(x, 0), color=color, lw=2, ls=dash, solid_capstyle="round", solid_joinstyle="round", dash_capstyle="butt", zorder=4)
        end = float(np.median(x, 0)[-1])
        ax.plot(at[-1], end, "o", ms=7, mfc=color, mec=SURFACE, mew=1.5, zorder=5, clip_on=False)
        if height:  # this line's end lies under another's: a short stroke beside its name
            ax.plot([at[-1] + 1100, at[-1] + 2500], [height, height], color=color, lw=2.4, solid_capstyle="round", clip_on=False)
        ax.annotate(name, (at[-1], end), xytext=(at[-1] + (3200 if height else 1100), end if height is None else height), color=INK, fontsize=10.5, va="center", annotation_clip=False)
    ax.axhline(HELD, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=3)
    ax.text(400, HELD + 0.014, "counts as learned (0.40)", color=INK2, fontsize=9.5, va="bottom", ha="left")
    ax.set_xlim(0, 50000)
    ax.set_ylim(0, 0.8)
    ax.set_xticks(range(0, 50001, 10000), [f"{k:,}" for k in range(0, 50001, 10000)])
    ax.set_yticks(np.arange(0, 0.81, 0.2), [f"{v:.1f}" for v in np.arange(0, 0.81, 0.2)])
    ax.grid(axis="y", color=RULE, lw=0.6, zorder=0)
    ax.tick_params(length=0, labelsize=10, labelcolor=INK2, pad=8)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Training steps", color=INK2, fontsize=10.5, labelpad=8)
    fig.text(0.025, 0.94, "The tiny spot is learned in its regions, among look-alikes, and late", color=INK, fontsize=15, weight="bold", va="center")
    fig.text(0.025, 0.875, "How well each code shows the spot (R², worse of T1 and FLAIR). Median of five networks (whole brain: ten); bands: lowest and highest.", color=INK2, fontsize=10, va="center")
    out = HERE / "course" / "first.png"
    fig.savefig(out, facecolor=SURFACE)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([["codes", "networks", "training step", "median R2", "lowest", "highest"], *rows])
    print(out)


if __name__ == "__main__":
    main()
