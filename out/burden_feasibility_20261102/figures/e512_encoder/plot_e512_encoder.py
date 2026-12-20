"""A plain picture of E512's encoder (stage 251; scan-only variant: stage 267's R): the layers as stage 228's FlatEncoder
builds them, how the two views are trained with the InfoNCE, and where its weights are. No data; no results.

    python plot_e512_encoder.py   # writes e512_encoder.png next to this file
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
EDGE, UNITS = 96, 512
LAYERS = [(16, 48), (32, 24), (64, 12), (64, 6)]  # (channels, edge) after each stride-2 convolution


def weights(cin, cout, k=4):
    return cin * cout * k**3 + cout


CONV = [weights(1, 16), weights(16, 32), weights(32, 64), weights(64, 64)]
LINEAR = 64 * 6**3 * UNITS + UNITS
BLUE, ORANGE, GREEN, GREY, RED = "#4C72B0", "#DD8452", "#55A868", "#8C8C8C", "#C44E52"


def box(ax, x, y, w, h, color, text, sub=None, alpha=0.9, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="black",
                                lw=1, alpha=alpha))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="white", weight="bold")
    if sub:
        ax.text(x + w / 2, y - 0.18, sub, ha="center", va="top", fontsize=8.5, color="black")


def arrow(ax, x0, y0, x1, y1, color="black", style="-|>", lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12, color=color, lw=lw, ls=ls))


def cube(ax, x, y, size, depth, color, label_top, label_bottom):
    """A block drawn as a front face plus a slanted top and side: size ~ spatial edge, depth ~ channels."""
    d = depth
    ax.add_patch(Rectangle((x, y), size * 0.35 + 0.05, size, fc=color, ec="black", lw=1, alpha=0.85))
    w = size * 0.35 + 0.05
    ax.fill([x, x + d, x + w + d, x + w], [y + size, y + size + d * 0.6, y + size + d * 0.6, y + size],
            fc=color, ec="black", lw=1, alpha=0.6)
    ax.fill([x + w, x + w + d, x + w + d, x + w], [y, y + d * 0.6, y + size + d * 0.6, y + size],
            fc=color, ec="black", lw=1, alpha=0.45)
    cx = x + (w + d) / 2
    ax.text(cx, y + size + d * 0.6 + 0.12, label_top, ha="center", va="bottom", fontsize=9, weight="bold")
    ax.text(cx, y - 0.15, label_bottom, ha="center", va="top", fontsize=8.5)
    return x + w + d


def main():
    fig = plt.figure(figsize=(15, 9.5))
    fig.suptitle("E512's encoder: one 3D scan in, 512 numbers (the code) out", fontsize=15, weight="bold", y=0.985)

    # --- top: the layers -----------------------------------------------------------------------------------------
    ax = fig.add_axes([0.02, 0.45, 0.96, 0.48])
    ax.set_xlim(0, 18.5)
    ax.set_ylim(-1.6, 4.6)
    ax.axis("off")
    base = 0.6
    x = cube(ax, 0.2, base, 3.0, 0.15, GREY, "input scan", f"{EDGE}×{EDGE}×{EDGE} voxels\n(2 mm, whole head)\n1 channel: the scan\n"
             "(original E512: 2, scan\n+ normative residual)")
    for i, ((c, e), w) in enumerate(zip(LAYERS, CONV)):
        arrow(ax, x + 0.1, base + 1.0, x + 0.75, base + 1.0)
        ax.text(x + 0.43, base + 1.25, f"conv {i + 1}", ha="center", fontsize=8, color=BLUE)
        x = cube(ax, x + 0.85, base, 3.0 * e / EDGE * 1.6 + 0.35, 0.15 + c / 64 * 0.9, BLUE, f"{c} channels × {e}³",
                 f"{c * e**3:,} values\n{w:,} weights")
    arrow(ax, x + 0.1, base + 0.6, x + 0.75, base + 0.6)
    ax.text(x + 0.43, base + 0.85, "flatten", ha="center", fontsize=8, color=ORANGE)
    fx = x + 0.85
    ax.add_patch(Rectangle((fx, base - 0.9), 0.28, 3.6, fc=ORANGE, ec="black", lw=1, alpha=0.85))
    ax.text(fx + 0.14, base + 2.85, "13,824", ha="center", fontsize=9, weight="bold")
    ax.text(fx + 0.14, base - 1.0, "64 × 6³\nnumbers\nin a row", ha="right", va="top", fontsize=8.5)
    lx = fx + 0.28
    for yy in (base - 0.7, base + 0.3, base + 1.3, base + 2.4):
        for ty in (base + 0.2, base + 0.7, base + 1.2):
            ax.plot([lx, lx + 2.6], [yy, ty], color=RED, lw=0.6, alpha=0.5)
    ax.text(lx + 1.45, base + 2.75, "one linear map\n13,824 → 512", ha="center", fontsize=9, weight="bold", color=RED)
    ax.text(lx + 1.45, base - 0.35, f"{LINEAR:,} weights\n(94% of all)", ha="center", va="top", fontsize=8.5, color=RED)
    cx = lx + 2.6
    ax.add_patch(Rectangle((cx, base + 0.1), 0.28, 1.2, fc=GREEN, ec="black", lw=1, alpha=0.9))
    ax.text(cx + 0.14, base + 1.45, "code", ha="center", fontsize=10, weight="bold", color=GREEN)
    ax.text(cx + 0.14, base - 0.05, "512\nnumbers", ha="center", va="top", fontsize=8.5)
    ax.text(10, 4.35, "Each convolution: 4×4×4 kernel, stride 2 (halves each side), then a GELU. No pooling, no "
            "normalisation layers.", ha="center", fontsize=10, style="italic")

    # --- bottom left: training -----------------------------------------------------------------------------------
    bx = fig.add_axes([0.02, 0.02, 0.6, 0.4])
    bx.set_xlim(0, 12)
    bx.set_ylim(0, 6.2)
    bx.axis("off")
    bx.text(0.1, 5.9, "How it is trained (InfoNCE, 20,000 steps, batches of 32 people)", fontsize=12, weight="bold")
    box(bx, 0.2, 3.6, 1.7, 0.9, GREY, "T1 scan")
    box(bx, 0.2, 1.2, 1.7, 0.9, GREY, "FLAIR scan")
    box(bx, 2.7, 3.6, 2.2, 0.9, BLUE, "encoder (T1)")
    box(bx, 2.7, 1.2, 2.2, 0.9, BLUE, "encoder (FLAIR)")
    bx.text(3.8, 2.85, "two copies, same starting\nweights, trained separately", ha="center", va="center", fontsize=8.5,
            color=BLUE)
    box(bx, 5.7, 3.6, 1.5, 0.9, GREEN, "code")
    box(bx, 5.7, 1.2, 1.5, 0.9, GREEN, "code")
    for y in (4.05, 1.65):
        arrow(bx, 1.95, y, 2.65, y)
        arrow(bx, 4.95, y, 5.65, y)
    arrow(bx, 6.45, 3.55, 6.45, 2.15, color=GREEN, style="<|-|>", lw=2)
    bx.text(7.4, 2.85, "same person:\npull together", ha="left", va="center", fontsize=9.5, color=GREEN, weight="bold")
    bx.text(7.4, 4.5, "the other 31 people in the batch\n(each batch = one person and their\n31 nearest look-alikes in the code):\n"
            "push apart", ha="left", va="top", fontsize=9.5, color=RED, weight="bold")
    bx.text(0.2, 0.55, "Augmentation: each scan shifted up to 3 voxels and rotated up to 3°. The code is what every "
            "result reads\n(memorisation, seed agreement, anatomy).", fontsize=9, va="top")

    # --- bottom right: where the weights are ---------------------------------------------------------------------
    cx_ = fig.add_axes([0.70, 0.14, 0.27, 0.24])
    conv_total = sum(CONV)
    names = ["conv 1", "conv 2", "conv 3", "conv 4", "linear map"]
    vals = CONV + [LINEAR]
    colors = [BLUE] * 4 + [RED]
    cx_.barh(names[::-1], [v / 1e6 for v in vals[::-1]], color=colors[::-1], alpha=0.85)
    for i, v in enumerate(vals[::-1]):
        cx_.text(v / 1e6 + 0.08, i, f"{v:,}", va="center", fontsize=8.5)
    cx_.set_xlim(0, 8.6)
    cx_.set_xlabel("weights (millions)")
    cx_.set_title(f"Where the weights are (per encoder)\nconvolutions {conv_total:,} · linear map {LINEAR:,}", fontsize=10.5,
                  weight="bold")
    cx_.spines[["top", "right"]].set_visible(False)
    fig.text(0.64, 0.025, "The linear map gives each of the 13,824 position × channel values\nits own weight to every code unit: the room where person-specific\ndetail can be stored.", fontsize=9, style="italic")

    out = HERE / "e512_encoder.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
