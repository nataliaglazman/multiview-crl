"""Schematic of the per-box T1-FLAIR InfoNCE code on stage 212's 256 boxes (stages 213-218). The image is a crop of
boxes256.png (the boxes on the MNI152 template; no ADNI scan)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FILL, EDGE = "#fbe3cf", "#c76a1f"

fig, ax = plt.subplots(figsize=(13, 5))
ax.set_xlim(0, 120)
ax.set_ylim(0, 40)
ax.axis("off")


def box(x, y, w, h, text, size=11):
    ax.add_patch(
        FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=FILL, ec=EDGE, lw=1.5)
    )
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=size, linespacing=1.4)


def arrow(x0, y0, x1, y1, label=None):
    ax.add_patch(
        FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=15, color="#444444", lw=1.5)
    )
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.2, label, ha="center", va="bottom", fontsize=10, color="#444444")


img = mpimg.imread(os.path.join(HERE, "boxes256.png"))
h, w = img.shape[:2]
sy, sx = h / 1415, w / 1253
thumb = img[int(128 * sy) : int(420 * sy), int(35 * sx) : int(280 * sx)]
tax = ax.inset_axes([1, 8, 23, 30], transform=ax.transData)
tax.imshow(thumb)
tax.axis("off")
ax.text(12.5, 4.5, "256 boxes\n(k-means on coordinates)", ha="center", va="center", fontsize=10.5)

YT, YF, YM = 33, 15, 24

for y, name in [(YT, "T1"), (YF, "FLAIR")]:
    box(31, y, 16, 10, f"{name} window\naround one box")
    box(53, y, 15, 10, f"{name} encoder")
    arrow(24.5, YM, 30.2, y)
    arrow(47.8, y, 52.2, y)
    arrow(68.8, y, 73.2, y)

box(74, YM, 16, 28, "Shared head\n+\nbox embedding")
arrow(90.8, YT, 97.7, YT, "z_T1")
arrow(90.8, YF, 97.7, YF, "z_FLAIR")
box(98.5, YM, 20, 28, "InfoNCE\n\npositive:\nsame subject\n\nnegatives:\nother subjects,\nsame box")

out = os.path.join(HERE, "diagram256.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print(out)
