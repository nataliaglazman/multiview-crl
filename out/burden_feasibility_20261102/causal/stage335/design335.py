"""Stage 335: a simple picture of the test (rules in NOTES.md). Four test people, FLAIR, the slice through the tiny spot: as stage 326's networks saw
them, and with six features drawn at one level in everyone (levels335.py).

    python causal/stage335/design335.py FULL.npy HIDDEN.npy      -> design335.png   (arrays of people x 64 x 64 x 64)"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2, ORANGE = "#191919", "#666666", "#f47230"
PEOPLE, SPOT = (0, 1, 4, 5), (35, 38, 38)


def slice_of(scan):
    x = np.asarray(scan, dtype=np.float32)[:, :, SPOT[2]].T
    low = float(np.median(np.r_[x[0], x[-1]]))  # the background, black in every picture
    return np.clip((x - low) / (np.percentile(x, 99.7) - low), 0, 1)[8:56, 8:56]


def main(full, hidden):
    rows = [(np.load(full, mmap_mode="r"), "Until now", "All eight features differ between people.",
             ["The spot is missed by", "the whole-brain network (0 of 10 runs)", "and in region 1 (0 of 10 runs)."]),
            (np.load(hidden, mmap_mode="r"), "The test", "Same people, same spot. Only brain size and the spot still differ.",
             ["Do they learn the spot now?", "5 whole-brain runs, 5 runs in region 1,", "about 7 hours on this PC."])]
    fig = plt.figure(figsize=(12.2, 6.7), dpi=180, facecolor="white")
    for r, (scans, name, what, words) in enumerate(rows):
        top = 0.80 - 0.355 * r
        fig.text(0.025, top + 0.012, name, color=INK, fontsize=13, weight="bold", va="bottom")
        fig.text(0.125, top + 0.013, what, color=INK2, fontsize=11.5, va="bottom")
        for k, i in enumerate(PEOPLE):
            ax = fig.add_axes([0.025 + 0.148 * k, top - 0.262, 0.142, 0.258])
            ax.imshow(slice_of(scans[i]), cmap="gray", origin="lower", vmin=0, vmax=1, interpolation="nearest")
            ax.add_patch(plt.Circle((SPOT[0] - 8, SPOT[1] - 8), 5.2, fill=False, ec=ORANGE, lw=1.8))
            ax.axis("off")
        for k, line in enumerate(words):
            fig.text(0.645, top - 0.085 - 0.046 * k, line, color=INK, fontsize=12.5, weight="bold" if k == 0 else "normal", va="center")
    fig.text(0.025, 0.945, "Hide the other features. Is the tiny spot learned then?", color=INK, fontsize=17, weight="bold", va="center")
    fig.text(0.025, 0.895, "Four simulated people, FLAIR scan. The spot is circled.", color=INK2, fontsize=11, va="center")
    fig.text(0.025, 0.105, "If yes:", color=INK, fontsize=12, weight="bold", va="center")
    fig.text(0.085, 0.105, "small features are lost because stronger ones get in the way, and a region helps when it holds fewer of them.", color=INK, fontsize=12, va="center")
    fig.text(0.025, 0.055, "If no:", color=INK, fontsize=12, weight="bold", va="center")
    fig.text(0.085, 0.055, "that idea is wrong, and I drop it.", color=INK, fontsize=12, va="center")
    fig.savefig(HERE / "design335.png", facecolor="white")
    print(HERE / "design335.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])
