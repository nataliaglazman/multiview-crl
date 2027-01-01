"""Stage 326: a picture of the design (what would be run), not of any result.

    python design326.py            writes design326.png beside this file

The two maps are measured on scans that exist (200 test subjects, FLAIR, the slice z = 38): how much each voxel differs
between two sets of scans of the same people, with and without the spot (stage 302's bank against the main bank), and with
sulcal width at 40% and at full strength (stage 295's bank against the main bank). Each map has its own colour scale, over
one person's scan. Thin lines: the borders of stage 151's 16 regions. The other numbers are from NOTES.md.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, INK2, RULE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
NEW, TINT, MARK = "#257de0", "#f3f8fe", "#f47230"
SLICE, W, H = 38, 100.0, 70.0


def change(bank):
    """Root-mean-square difference, voxel by voxel, between a bank and the main bank (the same people, 200 of them)."""
    pair = [np.load(D / b / "test_flair.npy", mmap_mode="r") for b in (bank, "bank_causal_nofield_fixedpos")]
    a, b = (np.stack([np.asarray(x[i], dtype=np.float32).reshape(64, 64, 64)[:, :, SLICE] for i in range(0, 1000, 5)]) for x in pair)
    return np.sqrt(np.square(a - b).mean(0)), a[np.argmax((b > 0).sum((1, 2)))]  # shown: the person with the largest slice


def panel(fig, box, bank, borders):
    size, scan = change(bank)
    ax = fig.add_axes(box)
    ax.imshow(scan.T, cmap="gray", origin="lower", vmin=0, vmax=float(scan.max()), interpolation="nearest")
    level = np.clip(size / np.quantile(size, 0.998), 0, 1)
    fire = LinearSegmentedColormap.from_list("fire", [(0.957, 0.447, 0.188, 0.0), (0.957, 0.447, 0.188, 1.0)])
    ax.imshow(level.T, cmap=fire, origin="lower", vmin=0, vmax=1, interpolation="nearest")
    for p in np.unique(borders[borders >= 0]):
        ax.contour((borders == p).T.astype(float), levels=[0.5], colors=["#ffffff"], linewidths=0.5, alpha=0.6)
    ax.set_xlim(8.5, 55.5)
    ax.set_ylim(8.5, 55.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def main():
    fig = plt.figure(figsize=(11, 7.7), dpi=200, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    text = lambda x, y, s, size=9.0, color=INK, weight="normal", ha="left": ax.text(
        x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va="center")

    text(2, 67, "Stage 326: what would be run", 15, weight="bold")
    text(2, 64.1, "Can 16 brain regions, fixed in advance, find two features that a network for the whole brain misses?", 10.2, INK2)

    text(2, 59.6, "1 · Two faint features, in the same scans", 12, weight="bold")
    borders = np.load(HERE.parent / "stage151" / "parcels.npz")["geometric"][:, :, SLICE]
    side = 20.5  # in x units; the y units are chosen so that the panels are square
    tall = side * 11 / 7.7 * H / W
    for x, bank in ((2, "bank_causal_nofield_fixedpos_s302a"), (24.5, "bank_causal_nofield_fixedpos_s295a40")):
        panel(fig, [x / W, (57.4 - tall) / H, side / W, tall / H], bank, borders)
    top = 57.4 - tall - 1.9
    text(2, top, "A small spot", 9.6, weight="bold")
    text(2, top - 2.0, "In one place, cut in two by", 8.6, INK2)
    text(2, top - 3.8, "the border of two regions.", 8.6, INK2)
    text(24.5, top, "Sulcal width, at 40%", 9.6, weight="bold")
    text(24.5, top - 2.0, "Spread over the brain,", 8.6, INK2)
    text(24.5, top - 3.8, "a little in every region.", 8.6, INK2)

    text(50, 59.6, "2 · Three kinds of code, two kinds of batches", 12, weight="bold")
    text(79.5, 56.4, "look-alike", 8.6, INK2, ha="center")
    text(91.5, 56.4, "random", 8.6, INK2, ha="center")
    cards = (("Whole brain", "1 network, 11 numbers", 10, "20 runs", 54.8),
             ("Whole brain, wide", "1 network, 128 numbers (a check on size)", 5, "10 runs", 45.7),
             ("16 regions", "1 network each, 16 × 8 = 128 numbers", 5, "160 runs", 36.6))
    for head, note, n, runs, y in cards:
        ours = head == "16 regions"
        ax.add_patch(FancyBboxPatch((50, y - 8.0), 48, 8.0, boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor=TINT if ours else SURFACE, edgecolor=NEW if ours else "#9a9a9a",
                                    linewidth=1.5 if ours else 0.9, zorder=1))
        text(51.5, y - 2.1, head, 11, weight="bold")
        text(51.5, y - 4.3, note, 8.4, INK2)
        text(51.5, y - 6.4, runs, 8.4, INK2)
        for cx in (79.5, 91.5):
            for i in range(n):
                ax.scatter([cx + (i % 5 - 2) * 1.9], [y - 4.0 - (i // 5 - (n // 5 - 1) / 2) * 2.3], s=46, color=NEW,
                           marker="s" if ours else "o", linewidths=0, zorder=3)
    text(50, 26.6, "Each mark is one finished code. Each square is made of 16 networks, one a region.", 8.2, INK2)

    ax.plot([2, 98], [23.6, 23.6], color=RULE, lw=0.9)
    text(2, 21.2, "What each answer would mean", 10.5, weight="bold")
    rows = (("Both found by the regions", "Regions fixed in advance recover faint features, small or widespread."),
            ("Only the spot", "Regions recover small features in one place, not widespread ones."),
            ("Only sulcal width", "A small feature needs a region placed on it."),
            ("Neither", "Fixed regions do not recover lost features."))
    for k, (left, right) in enumerate(rows):
        text(32, 21.2 - k * 2.2, left, 9.2, weight="bold")
        text(53, 21.2 - k * 2.2, right, 9.2)
    text(2, 11.0, "“Found”", 10.5, weight="bold")
    text(32, 11.0, "Readable in at least 4 of 5 codes, while the whole-brain code has it in at most 2 of 10.", 9.2, INK2)
    text(2, 8.4, "First", 10.5, weight="bold")
    text(32, 8.4, "Five pilot runs check that our best network really misses sulcal width at 40%.", 9.2, INK2)
    text(2, 4.4, "Orange: the parts of the scan that the feature changes (one slice; each map has its own scale). Thin lines: borders of the 16 regions.", 7.9, INK2)
    text(2, 2.5, "Look-alike batches: a person is trained beside 31 people with similar codes. Random: beside 31 people drawn at random.", 7.9, INK2)
    fig.savefig(HERE / "design326.png", facecolor=SURFACE)


if __name__ == "__main__":
    main()
