"""Stage 302: a picture of the design (what would be run), not of any result.

    python design302.py            writes design302.png beside this file

The scan panel is one test subject of the main bank (FLAIR, the slice z = 38). The stage's own bank is not built,
so the spot is drawn in as a ring at its planned place; the blue square is the region (the cube) in that slice and
the thin lines are the borders of stage 151's 16 parcels. The numbers are from causal/stage302/NOTES.md.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, INK2, RULE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
NEW, TINT, MARK = "#257de0", "#f3f8fe", "#f47230"
SUBJECT, SLICE = 0, 38
TARGET, CUBE = (35, 38), ((27, 43), (30, 46))  # in-plane: the spot's target, the cube's x and y ranges


def scan_panel(fig, box):
    image = np.asarray(np.load(D / "bank_causal_nofield_fixedpos" / "test_flair.npy", mmap_mode="r")[SUBJECT][:, :, SLICE],
                       dtype=np.float32)
    parcels = np.load(HERE.parent / "stage151" / "parcels.npz")["geometric"][:, :, SLICE]
    ax = fig.add_axes(box)
    ax.imshow(image.T, cmap="gray", origin="lower", vmin=0, vmax=float(image.max()), interpolation="nearest")
    for p in np.unique(parcels[parcels >= 0]):
        ax.contour((parcels == p).T.astype(float), levels=[0.5], colors=["#ffffff"], linewidths=0.45, alpha=0.55)
    (x0, x1), (y0, y1) = CUBE
    ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1, fill=False, edgecolor=NEW, linewidth=2.0))
    ax.add_patch(plt.Circle(TARGET, 2.6, fill=False, edgecolor=MARK, linewidth=1.8))
    ax.annotate("the new spot", xy=(TARGET[0] + 2.0, TARGET[1] + 2.0), xytext=(TARGET[0] + 11, TARGET[1] + 14),
                color="white", fontsize=8.5, ha="center",
                arrowprops=dict(arrowstyle="-", color=MARK, lw=1.1, shrinkA=1, shrinkB=0))
    ax.annotate("the region", xy=(x0 - 0.5, y1 - 2), xytext=(x0 - 11, y1 + 6), color="white", fontsize=8.5,
                ha="center", arrowprops=dict(arrowstyle="-", color=NEW, lw=1.1, shrinkA=1, shrinkB=0))
    ax.set_xlim(8.5, 55.5)
    ax.set_ylim(8.5, 55.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def graph(ax, x, top):
    """The generator's graph with the new edge brain -> spot."""
    nodes = {"brain": (15.0, -3.0), "ventricle": (4.5, -9.5), "thickness": (15.0, -9.5), "spot": (25.5, -9.5),
             "burden": (4.5, -16.0), "temporal": (15.0, -16.0), "sulcal": (15.0, -22.5), "lr": (25.5, -22.5)}
    edges = [("brain", "ventricle"), ("brain", "thickness"), ("ventricle", "burden"), ("burden", "temporal"),
             ("thickness", "temporal"), ("temporal", "sulcal"), ("brain", "spot")]
    w, h = 8.4, 3.2
    for a, b in edges:
        (ax0, ay0), (bx0, by0) = nodes[a], nodes[b]
        new = b == "spot"
        dx, dy = bx0 - ax0, by0 - ay0
        if abs(dx) < 0.1:
            start, end = (x + ax0, top + ay0 - h / 2), (x + bx0, top + by0 + h / 2)
        elif abs(dy) < 0.1:
            start, end = (x + ax0 + w / 2 * np.sign(dx), top + ay0), (x + bx0 - w / 2 * np.sign(dx), top + by0)
        else:
            start, end = (x + ax0 + np.sign(dx) * w / 4, top + ay0 - h / 2), (x + bx0 - np.sign(dx) * w / 4, top + by0 + h / 2)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, lw=1.9 if new else 1.0,
                                     color=MARK if new else "#9a9a9a", zorder=2))
    for name, (nx, ny) in nodes.items():
        new = name == "spot"
        ax.add_patch(FancyBboxPatch((x + nx - w / 2, top + ny - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.7",
                                    facecolor="#fff4ec" if new else SURFACE, edgecolor=MARK if new else "#9a9a9a",
                                    linewidth=1.6 if new else 0.9, zorder=3))
        ax.text(x + nx, top + ny, name, fontsize=8.6, color=INK, ha="center", va="center", zorder=4,
                fontweight="bold" if new else "normal")
    ax.text(x + 24.6, top - 5.2, "new link", fontsize=8.4, color=INK, ha="center", va="center")


def dots(ax, cx, top):
    for i in range(10):
        ax.scatter([cx + (i % 5 - 2) * 2.0], [top - (i // 5) * 2.0], s=52, color=NEW, linewidths=0, zorder=3)


def main():
    fig = plt.figure(figsize=(11, 7.2), dpi=200, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 65.45)
    ax.axis("off")

    ax.text(2, 62.3, "Stage 302: what would be run", fontsize=15, fontweight="bold", color=INK, va="center")
    ax.text(2, 59.4, "The usual synthetic scans plus one new spot. It is faint, it lies wholly inside one region, "
            "and its size is partly caused by brain size.", fontsize=10.2, color=INK2, va="center")

    heads = [(2, "1 · The new spot"), (36, "2 · Its place in the causal graph"), (69, "3 · The training runs")]
    for x, head in heads:
        ax.text(x, 55.4, head, fontsize=12, fontweight="bold", color=INK, va="center")

    # 1. the scan
    scan_panel(fig, [0.02, (53.2 - 27.0) / 65.45, 0.2475, 27.0 / 65.45])
    for k, line in enumerate(("Fainter: a smaller spot, in two strengths",
                              "(the weaker one only if needed).",
                              "Inside one region: the blue square holds",
                              "all of it, in every one of 3,400 people.")):
        ax.text(2, 24.4 - k * 1.95 - (0.5 if k >= 2 else 0), line, fontsize=8.9, color=INK if k in (0, 2) else INK2,
                va="center")

    # 2. the graph
    graph(ax, 36.5, 54.0)
    for k, line in enumerate(("The spot's size = 0.6 × brain size + its own part.",
                              "Only the own part counts: a code can guess",
                              "the rest from brain size.")):
        ax.text(36, 27.4 - k * 1.95, line, fontsize=8.9, color=INK if k == 0 else INK2, va="center")

    # 3. the runs
    cards = [("Whole scan", "11 units (three spare)", 52.6, 1), ("The region only", "8 units, two kinds of batches", 37.4, 2)]
    for head, note, top, groups in cards:
        ax.add_patch(FancyBboxPatch((69, top - 13.2), 29, 13.2, boxstyle="round,pad=0,rounding_size=0.9",
                                    facecolor=TINT, edgecolor=NEW, linewidth=1.1, zorder=1))
        ax.text(70.6, top - 2.3, head, fontsize=11.5, fontweight="bold", color=INK, va="center")
        ax.text(70.6, top - 4.7, note, fontsize=8.8, color=INK2, va="center")
        for g in range(groups):
            cx = 83.5 if groups == 1 else 76.5 + g * 14.0
            dots(ax, cx, top - 7.6)
        ax.text(83.5, top - 11.9, f"{10 * groups} runs", fontsize=8.8, color=INK, ha="center", va="center")

    ax.plot([2, 98], [15.6, 15.6], color=RULE, lw=0.9)
    ax.text(2, 13.4, "What is asked", fontsize=10.5, fontweight="bold", color=INK, va="center")
    asks = (("Q1", "Does the region's code learn the spot where the whole-scan code misses it?"),
            ("Q2", "The missing spot biases a treatment-effect estimate. Does adding the region's code remove the bias?"))
    for k, (tag, text) in enumerate(asks):
        ax.text(20, 13.4 - k * 2.3, tag, fontsize=9.4, fontweight="bold", color=INK, va="center")
        ax.text(23.5, 13.4 - k * 2.3, text, fontsize=9.4, color=INK, va="center")
    ax.text(2, 7.6, "First", fontsize=10.5, fontweight="bold", color=INK, va="center")
    ax.text(20, 7.6, "Five pilot runs on the whole scan check that it misses the spot. If it learns it, the weaker "
            "strength is built and tried.", fontsize=9.4, color=INK2, va="center")
    ax.text(2, 3.6, "Each dot is one training run: E's network, 20,000 steps, seeds 6–15; 30 runs in the test. "
            "“Learn”: the spot's own part is readable from the code in at least 8 of 10 runs.", fontsize=7.9,
            color=INK2, va="center")
    ax.text(2, 1.8, "Scan: one test subject of the main bank, FLAIR. The spot is drawn in (its bank is not built "
            "yet). Thin lines: the 16 existing parcels; the spot sits on a border, so the test uses its own region.",
            fontsize=7.9, color=INK2, va="center")

    out = HERE / "design302.png"
    fig.savefig(out, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
