"""A simple PNG of stage 232's post-hoc merged graph (tau PET as one node, the ten scores as one cognition node), from
the edges rebuilt exactly out of its returned correlation matrices (posthoc232_merged.py). Biomarkers, tier 0,
cognition and the one box linked to cognition; the other 31 boxes are left out.

    python plot232_merged_graph.py OUT.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

NODES = {  # name: (x, y, label, fill)
    "age": (0.0, 3.0, "Age", "#e6e6e6"),
    "apoe4": (0.0, 0.6, "APOE4", "#e6e6e6"),
    "nfl": (1.7, 3.0, "NfL", "#dbe8f6"),
    "ab42_40": (1.7, 0.6, "Aβ42/40", "#dbe8f6"),
    "gfap": (3.4, 3.6, "GFAP", "#dbe8f6"),
    "ptau217": (3.4, 1.8, "pTau217", "#dbe8f6"),
    "tau_pet": (5.2, 1.8, "tau PET\n(two measures\nmerged)", "#c9dcf2"),
    "box224": (5.2, 0.1, "box 224\n(right temporal\nhorn)", "#e3f0dc"),
    "cognition": (7.0, 1.8, "cognition\n(ten scores\nas one)", "#fbe3cc"),
}
EDGES = [  # (from, to, direction set by the tiers rather than the data)
    ("age", "nfl", True), ("apoe4", "ab42_40", True), ("nfl", "ptau217", False), ("nfl", "gfap", False),
    ("ptau217", "gfap", False), ("ptau217", "ab42_40", False), ("tau_pet", "ptau217", False),
    ("tau_pet", "cognition", True), ("box224", "cognition", True),
]


def size(label, w=1.25, h=0.72):
    return w, h * (1.35 if "\n" in label else 1.0)


def border(x0, y0, x1, y1, w, h, pad=0.06):
    """Where the segment from the centre (x0, y0) towards (x1, y1) leaves a w x h box (plus pad)."""
    dx, dy = x1 - x0, y1 - y0
    t = min((w / 2 + pad) / abs(dx) if dx else float("inf"), (h / 2 + pad) / abs(dy) if dy else float("inf"))
    return x0 + t * dx, y0 + t * dy


def main(out):
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=150)
    ax.set_xlim(-0.9, 7.9)
    ax.set_ylim(-0.95, 4.75)
    ax.axis("off")
    for k, (x, y, label, fill) in NODES.items():
        w, hh = size(label)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - hh / 2), w, hh, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fill, ec="#555555", lw=1.0, zorder=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=9.5, zorder=3)
    for a, b, tiers in EDGES:
        (x0, y0), (x1, y1) = NODES[a][:2], NODES[b][:2]
        start = border(x0, y0, x1, y1, *size(NODES[a][2]))
        end = border(x1, y1, x0, y0, *size(NODES[b][2]))
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, lw=1.6,
                                     color="#9a9a9a" if tiers else "#1f3b63", shrinkA=0, shrinkB=0, zorder=1))
    ax.text(3.5, 4.55, "Latest causal graph: stage 232, tau PET merged (post hoc)", ha="center", fontsize=12,
            weight="bold")
    ax.plot([-0.6, -0.25], [-0.68, -0.68], color="#1f3b63", lw=1.6)
    ax.text(-0.15, -0.68, "direction from the data (PC)", va="center", fontsize=8.5)
    ax.plot([2.6, 2.95], [-0.68, -0.68], color="#9a9a9a", lw=1.6)
    ax.text(3.05, -0.68, "direction set by the tiers, not the data", va="center", fontsize=8.5)
    fig.text(0.5, 0.015, "PC (Fisher z, α .01) on A1's 303 subjects, full sample; the same in all three seeds. Sex and 31 "
             "of the 32 boxes are not shown (none touches a biomarker or cognition).\nStage 237, 100 80% subsamples "
             "per seed: tau PET – cognition in all of them; box 224 – cognition in .84/.99/.58; the other edges "
             "not tested.\nAn edge means PC found no set that separates the pair; it is not proof of cause.",
             ha="center", fontsize=7.5, color="#444444")
    fig.savefig(out, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1])
