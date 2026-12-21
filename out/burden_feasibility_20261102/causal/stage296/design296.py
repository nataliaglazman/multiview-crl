"""Stage 296: a picture of the design (what is run), not of any result.

    python design296.py            writes design296.png beside this file

The two scan panels are one test subject of bank L (FLAIR, the slice through the spot): the whole scan, and the
same slice with every voxel outside parcel g09 set to zero, which is what a regional run sees. The numbers drawn
are from causal/stage296/NOTES.md ("Known before these rules" and "Arms").
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, INK2, RULE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
NEW, TINT, MARK = "#257de0", "#f3f8fe", "#f47230"
SUBJECT, PARCEL = 0, 9


def scan_slices():
    """The slice through the spot: bank L's scan, the parcel's mask there, the spot's and the lesion's places."""
    bank_l = np.load(D / "bank_causal_nofield_fixedpos_s283l" / "test_flair.npy", mmap_mode="r")[SUBJECT]
    main = np.load(D / "bank_causal_nofield_fixedpos" / "test_flair.npy", mmap_mode="r")[SUBJECT]
    changed = np.abs(np.asarray(bank_l, dtype=np.float32) - np.asarray(main, dtype=np.float32)) > 1e-6
    spot = np.argwhere(changed).mean(0)  # the only voxels that differ from the main bank are the spot's
    k = int(round(spot[2]))
    mask = np.load(HERE.parent / "stage151" / "parcels.npz")["geometric"][:, :, k] == PARCEL
    return np.asarray(bank_l[:, :, k], dtype=np.float32), mask, spot[:2], np.array([27.0, 22.0])


def panel(fig, box, image, mask, spot, lesion, masked):
    ax = fig.add_axes(box)
    shown = np.where(mask, image, 0.0) if masked else image
    ax.imshow(shown.T, cmap="gray", origin="lower", vmin=0, vmax=float(image.max()), interpolation="nearest")
    ax.contour(mask.T.astype(float), levels=[0.5], colors=[NEW], linewidths=1.6)
    ax.add_patch(plt.Circle(spot, 4.6, fill=False, edgecolor=MARK, linewidth=1.6))
    if not masked:
        ax.annotate("the weak spot", xy=(spot[0] + 3.4, spot[1] + 3.4), xytext=(spot[0] - 1, spot[1] + 17),
                    color="white", fontsize=8.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color=MARK, lw=1.1, shrinkA=1, shrinkB=0))
        ax.annotate("the lesion", xy=(lesion[0], lesion[1] - 3.2), xytext=(lesion[0] - 5, lesion[1] - 11),
                    color="white", fontsize=8.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color="white", lw=0.9, shrinkA=1, shrinkB=0))
    ax.set_xlim(8.5, 55.5)  # the brain's extent in this slice, with a margin
    ax.set_ylim(8.5, 55.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def dots(ax, cx, top):
    for i in range(10):
        ax.scatter([cx + (i % 5 - 2) * 2.15], [top - 3.4 - (i // 5) * 2.15], s=62, color=NEW, linewidths=0, zorder=3)


def main():
    image, mask, spot, lesion = scan_slices()
    fig = plt.figure(figsize=(11, 7.2), dpi=200, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 65.45)
    ax.axis("off")

    ax.text(2, 62.3, "Stage 296: what is run", fontsize=15, fontweight="bold", color=INK, va="center")
    ax.text(2, 59.4, "One synthetic bank with a second small spot whose size varies only a little between subjects "
            "(a weak feature).", fontsize=10.2, color=INK2, va="center")
    ax.text(2, 57.0, "The same network is trained on the whole scan and on one region of it.", fontsize=10.2,
            color=INK2, va="center")

    rows = [
        ("Whole scan", "what the usual code sees", "Q1 · Does the whole-brain\ncode learn the weak spot?",
         [("9 units", "matched width"), ("11 units", "two spare units")], 53.6, False),
        ("Region g09 only", "everything else set to zero", "Q2 · Does the region's\ncode learn it?",
         [("8 units", "same batches as above"), ("8 units", "random batches")], 32.4, True),
    ]
    for title, sub, question, cells, top, masked in rows:
        ax.text(2, top - 1.2, title, fontsize=12.5, fontweight="bold", color=INK, va="center")
        ax.text(2, top - 3.6, sub, fontsize=9, color=INK2, va="center")
        ax.text(2, top - 9.2, question, fontsize=9.4, color=INK, va="center", fontweight="bold", linespacing=1.35)
        # the scan panel: 18.2 units square in the 100 x 65.45 frame
        panel(fig, [0.27, (top - 18.6) / 65.45, 0.182, 18.2 / 65.45], image, mask, spot, lesion, masked)
        for j, (head, note) in enumerate(cells):
            x = 52.0 + j * 23.0
            ax.add_patch(FancyBboxPatch((x, top - 18.2), 20.0, 17.6, boxstyle="round,pad=0,rounding_size=0.9",
                                        facecolor=TINT, edgecolor=NEW, linewidth=1.1, zorder=1))
            ax.text(x + 10, top - 3.0, head, fontsize=12, fontweight="bold", color=INK, ha="center", va="center")
            ax.text(x + 10, top - 5.4, note, fontsize=8.8, color=INK2, ha="center", va="center")
            dots(ax, x + 10, top - 5.6)
            ax.text(x + 10, top - 15.6, "10 new runs", fontsize=8.8, color=INK, ha="center", va="center")
    ax.annotate("", xy=(51.0, 44.6), xytext=(46.4, 44.6), arrowprops=dict(arrowstyle="-|>", color="#9a9a9a", lw=1.0))
    ax.annotate("", xy=(51.0, 23.4), xytext=(46.4, 23.4), arrowprops=dict(arrowstyle="-|>", color="#9a9a9a", lw=1.0))

    ax.plot([2, 98], [12.4, 12.4], color=RULE, lw=0.9)
    ax.text(2, 10.3, "How it is read", fontsize=10.5, fontweight="bold", color=INK, va="center")
    for k, (case, meaning) in enumerate((
            ("Whole scan: no.  Region: yes.", "A region learns a local feature the whole-brain code misses."),
            ("Whole scan: yes, at both widths.", "Not a test. Repeat once with a weaker spot."),
            ("Region: no.", "The region does not help here."))):
        ax.text(20, 10.3 - k * 2.2, case, fontsize=9.2, color=INK, va="center")
        ax.text(47, 10.3 - k * 2.2, meaning, fontsize=9.2, color=INK2, va="center")
    ax.text(2, 2.6, "Each dot is one training run: E's network, 20,000 steps, seeds 6–15; 40 new runs. "
            "“Learn”: the spot is readable from the code in at least 8 of 10 runs.", fontsize=7.9, color=INK2,
            va="center")
    ax.text(2, 0.9, "Scans: one test subject, FLAIR, the slice through the spot. Blue outline: parcel g09 (made "
            "without labels). Orange ring: the spot.", fontsize=7.9, color=INK2, va="center")

    out = HERE / "design296.png"
    fig.savefig(out, facecolor=SURFACE)
    print(out, "spot at", np.round(spot, 1))


if __name__ == "__main__":
    main()
