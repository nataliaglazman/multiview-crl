"""The parcel approach in one figure (stage 172's D80): label-free parcels; each parcel's T1 and FLAIR crop through one
encoder per view and a dense readout to an 8-unit block; the 16 blocks as each view's code; and the contrastive match of
the two views' blocks, parcel by parcel, inside a batch of the parcel's own neighbours. A real synthetic-bank subject and
stage 151's real parcels.

    python approach.py [OUT_DIR]       (writes approach.png and approach.pdf)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, MID, LIGHT, PALE = "#222222", "#7a7a7a", "#d4d4d4", "#f3f3f3"
ACCENT, ACCENT_FILL = "#c2562b", "#f2d6c9"
PARCEL, SUBJECT, SLICE = 9, 3, 31
SMALL = 6.3

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "axes.linewidth": 0})


def load():
    labels = np.load(D / "causal/stage151/parcels.npz")["geometric"]
    t1 = np.asarray(np.load(D / "bank_causal_nofield_fixedpos/test_t1_04.npy", mmap_mode="r")[SUBJECT], np.float32)
    fl = np.asarray(np.load(D / "bank_causal_nofield_fixedpos/test_flair.npy", mmap_mode="r")[SUBJECT], np.float32)
    return labels, t1, fl


def arrow(ax, a, b, color=INK, lw=0.8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, shrinkA=0, shrinkB=0))


def cells(ax, x, y, w, h, n, fill, edge, lw=0.5, highlight=None):
    for i in range(n):
        on = highlight is not None and i == highlight
        ax.add_patch(Rectangle((x, y + i * h / n), w, h / n, facecolor=ACCENT_FILL if on else fill,
                               edgecolor=ACCENT if on else edge, lw=lw, zorder=3 if on else 2))


def title(fig, x, text):
    fig.text(x, 0.965, text, fontsize=7.6, color=INK, va="center", fontweight="bold")


def main(out):
    labels, t1, fl = load()
    fig = plt.figure(figsize=(7.4, 2.75), dpi=300)
    fig.patch.set_facecolor("white")
    gray = matplotlib.colormaps["gray"].copy()
    gray.set_bad("white")

    # (a) the brain cut into label-free parcels
    ax = fig.add_axes([0.0, 0.06, 0.205, 0.82])
    sl = labels[:, :, SLICE].T
    img = np.ma.masked_where(sl < 0, t1[:, :, SLICE].T)
    up = 6
    big = ndimage.zoom(sl, up, order=0)
    ax.imshow(img, cmap=gray, origin="lower", interpolation="nearest", extent=(0, 64, 0, 64))
    xs = (np.arange(big.shape[1]) + 0.5) / up
    ys = (np.arange(big.shape[0]) + 0.5) / up
    for k in np.unique(sl[sl >= 0]):
        ax.contour(xs, ys, (big == k).astype(float), levels=[0.5], colors=["white"], linewidths=0.9)
    ax.contourf(xs, ys, (big == PARCEL).astype(float), levels=[0.5, 1.5], colors=[ACCENT], alpha=0.35)
    ax.contour(xs, ys, (big == PARCEL).astype(float), levels=[0.5], colors=[ACCENT], linewidths=1.3)
    cy, cx = ndimage.center_of_mass(sl == PARCEL)
    ax.annotate("one parcel", xy=(cx + 6, cy + 9), xytext=(50, 67), fontsize=SMALL, color=ACCENT, ha="center",
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.6))
    ax.set_xlim(-2, 66)
    ax.set_ylim(-2, 71)
    ax.set_axis_off()
    ax.text(32, -3, "geometric regions, drawn\nwithout any labels", ha="center", va="top", fontsize=SMALL, color=MID)
    title(fig, 0.005, "a   16 parcels")

    # (b) one parcel, two views: crop, encoder, feature map, dense readout, MLP, 8-unit block, the view's code
    ax = fig.add_axes([0.215, 0.0, 0.50, 0.92])
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.8)
    ax.set_axis_off()
    m = labels == PARCEL
    idx = np.argwhere(m)
    lo, hi = idx.min(0), idx.max(0) + 1
    ax.text(3.2, 4.62, "CNN encoder: one per view,\nshared by all 16 parcels", ha="center", va="center",
            fontsize=SMALL, color=MID)
    for row, (name, vol) in enumerate((("T1", t1), ("FLAIR", fl))):
        y = 2.55 - row * 2.2
        crop = np.ma.masked_where(~m[lo[0]:hi[0], lo[1]:hi[1], SLICE].T, vol[lo[0]:hi[0], lo[1]:hi[1], SLICE].T)
        ax.imshow(crop, cmap=gray, extent=(0.1, 1.6, y, y + 1.5), origin="lower", interpolation="nearest")
        ax.add_patch(Rectangle((0.1, y), 1.5, 1.5, fill=False, edgecolor=ACCENT, lw=0.9))
        ax.text(0.85, y + 1.6, name, ha="center", va="bottom", fontsize=7, color=INK)
        arrow(ax, (1.75, y + 0.75), (2.35, y + 0.75))
        ax.add_patch(Polygon([(2.45, y + 0.05), (2.45, y + 1.45), (3.95, y + 1.05), (3.95, y + 0.45)],
                             closed=True, facecolor=LIGHT, edgecolor=INK, lw=0.6))
        ax.text(3.2, y + 0.75, "encoder", ha="center", va="center", fontsize=6.6, color=INK)
        arrow(ax, (4.05, y + 0.75), (4.6, y + 0.75))
        for d in range(3):  # the feature map: a few stacked channels
            ax.add_patch(Rectangle((4.7 + d * 0.12, y + 0.3 + d * 0.12), 0.8, 0.8, facecolor=PALE, edgecolor=MID,
                                   lw=0.5, zorder=2 + d))
        arrow(ax, (5.85, y + 0.75), (6.35, y + 0.75))
        for i in range(4):
            for j in range(4):
                ax.add_patch(Rectangle((6.45 + i * 0.25, y + 0.25 + j * 0.25), 0.25, 0.25, facecolor="white",
                                       edgecolor=MID, lw=0.4))
        arrow(ax, (7.55, y + 0.75), (8.05, y + 0.75))
        ax.add_patch(Rectangle((8.15, y + 0.45), 0.7, 0.6, facecolor=LIGHT, edgecolor=INK, lw=0.6))
        ax.text(8.5, y + 0.75, "MLP", ha="center", va="center", fontsize=6.3, color=INK)
        arrow(ax, (8.95, y + 0.75), (9.45, y + 0.75))
        cells(ax, 9.55, y + 0.05, 0.3, 1.4, 8, ACCENT_FILL, ACCENT)
        arrow(ax, (10.0, y + 0.75), (10.75, y + 0.75), color=MID, lw=0.6)
        cells(ax, 10.85, y - 0.05, 0.28, 1.6, 16, "white", MID, lw=0.4, highlight=PARCEL)
        ax.text(11.28, y + 0.75, f"{name}\ncode", ha="left", va="center", fontsize=SMALL, color=INK)
        if row == 1:
            for x, word in ((0.85, "crop"), (4.95, "features"), (6.95, "dense readout"), (9.7, "block"),
                            (11.0, "code")):
                ax.text(x, y - 0.12, word, ha="center", va="top", fontsize=SMALL, color=INK)
    ax.text(6.3, -0.42, "crop: voxels outside the parcel set to 0  ·  dense readout: a 4×4×4 grid that keeps "
            "position\nblock: 8 units per parcel  ·  code: the 16 blocks together, 128 units per view",
            ha="center", va="top", fontsize=SMALL, color=MID, linespacing=1.4)
    title(fig, 0.215, "b   each parcel, each view, turned into an 8-unit block")

    # (c) match the views, parcel by parcel, within a batch of the parcel's neighbours
    ax = fig.add_axes([0.735, 0.0, 0.265, 0.92])
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 4.8)
    ax.set_axis_off()
    ys = np.linspace(3.75, 0.95, 5)
    ax.text(1.05, 4.25, "T1 blocks", ha="center", fontsize=6.8, color=INK)
    ax.text(4.95, 4.25, "FLAIR blocks", ha="center", fontsize=6.8, color=INK)
    for k, y in enumerate(ys):
        on = k == 1
        for x in (0.7, 4.6):
            ax.add_patch(Rectangle((x, y - 0.2), 0.7, 0.4, facecolor=ACCENT_FILL if on else "white",
                                   edgecolor=ACCENT if on else MID, lw=0.6))
        ax.text(0.55, y, f"s{k + 1}", ha="right", va="center", fontsize=SMALL, color=MID)
    for j, y2 in enumerate(ys):
        if j != 1:
            ax.plot([1.45, 4.55], [ys[1], y2], color=LIGHT, lw=0.7, zorder=1, ls=(0, (3, 2)))
    ax.plot([1.45, 4.55], [ys[1], ys[1]], color=ACCENT, lw=1.4, zorder=3)
    ax.text(3.0, ys[1] + 0.1, "same subject:\npull together", ha="center", va="bottom", fontsize=SMALL, color=ACCENT,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    ax.text(3.0, ys[3] - 0.05, "other subjects:\npush apart", ha="center", va="center", fontsize=SMALL, color=MID,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.text(3.0, 0.42, "batch = subjects that are neighbours\nin this parcel's own block; one loss\n"
            "per parcel, averaged over the 16", ha="center", va="top", fontsize=SMALL, color=MID)
    title(fig, 0.735, "c   contrastive loss, parcel by parcel")

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"approach.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.03)
    print(f"wrote {out / 'approach.png'} and .pdf")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
