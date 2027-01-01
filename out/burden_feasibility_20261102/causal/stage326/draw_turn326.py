"""Stage 326: a picture of what the two regions that contain the spot learn, step by step (look-alike batches, seeds 6-10). In g01 thickness and
sulcal width fill the training and the spot never comes; g09 shows neither of them, and the spot comes.

    python causal/stage326/draw_turn326.py         -> course/turn.png and course/turn.csv, from course/features.json; nothing is read anew

Lines are medians of five networks. An R2 below zero is drawn at zero. Step 0 is the untrained network."""

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2, RULE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
STEPS, SEEDS, HELD = (0, 10000, 20000, 30000, 40000, 50000), range(6, 11), 0.40
FEATURES = {"thickness": (4, "#338ced"), "sulcal width": (7, "#1a9e77"), "the spot": (3, "#f47230")}
PANELS = [("g01", "Region 1: thickness and sulcal width show here too"), ("g09", "Region 2: neither of them shows here")]


def main():
    reads = json.loads((HERE / "course" / "features.json").read_text())
    fig, rows = plt.figure(figsize=(11.6, 5.9), dpi=200, facecolor=SURFACE), []
    for p, (region, title) in enumerate(PANELS):
        ax = fig.add_axes([0.05 + 0.48 * p, 0.195, 0.335, 0.56], facecolor=SURFACE)
        for name, (i, color) in FEATURES.items():
            y = [statistics.median(min(v[i] for v in reads[f"{region} alike s{s} @{k}"]) for s in SEEDS) for k in STEPS]
            rows += [[region, name, k, f"{v:.3f}"] for k, v in zip(STEPS, y)]
            y = [max(v, 0) for v in y]
            front = 5 if name == "the spot" else 4
            ax.plot(STEPS, y, color=color, lw=2.6 if name == "the spot" else 2, solid_capstyle="round", solid_joinstyle="round", zorder=front, clip_on=False)
            ax.plot(STEPS[-1], y[-1], "o", ms=7, mfc=color, mec=SURFACE, mew=1.5, zorder=front + 1, clip_on=False)
            if y[-1] > 0.1 or region == "g01":
                ax.text(52000, y[-1], name, color=INK, fontsize=10.5, va="center", weight="bold" if name == "the spot" else "normal")
        if region == "g09":  # two lines on top of each other at zero: one name with both colours
            for k, name in enumerate(("sulcal width", "thickness")):
                at = 0.0 + 0.065 * k
                ax.plot([52000, 54600], [at, at], color=FEATURES[name][1], lw=2.4, solid_capstyle="round", clip_on=False)
                ax.text(56000, at, name, color=INK, fontsize=10.5, va="center")
        ax.axhline(HELD, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=3)
        x, y, ha, va = (49600, HELD - 0.02, "right", "top") if region == "g01" else (400, HELD + 0.018, "left", "bottom")  # where no line runs
        ax.text(x, y, "counts as learned (0.40)", color=INK2, fontsize=9, ha=ha, va=va)
        ax.set_xlim(0, 50000)
        ax.set_ylim(0, 1)
        ax.set_xticks(range(0, 50001, 10000), [f"{k:,}" for k in range(0, 50001, 10000)])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
        ax.grid(axis="y", color=RULE, lw=0.6, zorder=0)
        ax.tick_params(length=0, labelsize=9.5, labelcolor=INK2, pad=8)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel("Training steps", color=INK2, fontsize=10, labelpad=6)
        ax.text(0, 1.06, title, transform=ax.transAxes, color=INK, fontsize=11.5, weight="bold", va="bottom")
    fig.text(0.02, 0.945, "Same spot, two regions: only the one without other fine features learns it", color=INK, fontsize=15, weight="bold", va="center")
    fig.text(0.02, 0.885, "How well the code shows each feature (R², worse of T1 and FLAIR). Median of five networks, trained on batches of look-alikes.", color=INK2, fontsize=10, va="center")
    fig.text(0.02, 0.04, "Not drawn: brain size, left–right and ventricles (learned early where they show), the temporal lobe (0.13 at most) and lesion burden (region 2 holds part of it: 0.28 at step 10,000,\n"
             "0.38 at 50,000). A reader trained with the true labels sees the spot equally well in both regions (0.75 and 0.77).", color=INK2, fontsize=8.5, va="center", linespacing=1.5)
    out = HERE / "course" / "turn.png"
    fig.savefig(out, facecolor=SURFACE)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([["region", "feature", "training step", "median R2"], *rows])
    print(out)


if __name__ == "__main__":
    main()
