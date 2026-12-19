"""c512 against E512: the two 512-unit contrastive networks on ADNI, side by side.
c512: stage 150's runs (adni_n4_96_codebatch_predict1_c512_20k_j3_sS): the recipe's conv backbone (reference/flags.txt:
--encoder-architecture conv, 64 hidden channels, 2 residual layers, downscale 4), TailCode with its BatchNorm gauge, and
a head 448 -> 100 -> 512. E512: stage 251's arm E (--backbone ae in stage228/warm.py): stage 157's autoencoder encoder,
whose linear map's outputs are the code. Facts from causal/stage251/NOTES.md and stage228/warm.py; no numbers read.

    python c512_vs_e512.py [OUT_DIR]     (writes c512_vs_e512.png and .pdf)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MID, LINE = "#222222", "#6b6b6b", "#bdbdbd"
SHARED, C_ONLY, E_ONLY = "#f2f2f2", "#fde3d6", "#d6e7fb"  # light fills; text stays in INK
C_EDGE, E_EDGE = "#f47230", "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})

W, H, GAP = 1.55, 0.95, 0.38
COLS = [i * (W + GAP) for i in range(6)]
ROWS = {"c512": (
    ("Input", "scan + its\nnormative residual\n96³", "shared"),
    ("Backbone", "convolutions,\n2 residual blocks\n→ 64 × 24³ map", "c"),
    ("TailCode", "whole-map mean\n+ tail means\n→ 448 values", "c"),
    ("Gauge", "BatchNorm:\nbatch statistics\nin training,\nrunning at test", "c"),
    ("Head", "448 → 100 → 512", "c"),
    ("Code", "512 units", "shared"),
), "E512": (
    ("Input", "scan + its\nnormative residual\n96³", "shared"),
    ("Encoder", "4 stride-2 convs\n(16, 32, 64, 64 ch)\n→ 64 × 6³ map", "e"),
    ("Flatten", "→ 13,824 values", "e"),
    (None, "no gauge", "none"),
    ("Linear map", "13,824 → 512", "e"),
    ("Code", "512 units", "shared"),
)}
LOSS = {"c512": "Loss: InfoNCE + cross-view prediction term", "E512": "Loss: InfoNCE only"}


def box(ax, x, y, title, body, kind):
    face, edge, ls = {"shared": (SHARED, LINE, "-"), "c": (C_ONLY, C_EDGE, "-"), "e": (E_ONLY, E_EDGE, "-"),
                      "none": ("white", LINE, (0, (3, 2)))}[kind]
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.08", fc=face, ec=edge, lw=0.9,
                                ls=ls))
    if title is None:
        ax.text(x + W / 2, y + H / 2, body, ha="center", va="center", color=MID, style="italic", fontsize=7.5)
        return
    ax.text(x + W / 2, y + H - 0.17, title, ha="center", va="center", color=INK, weight="bold", fontsize=7.8)
    ax.text(x + W / 2, y + H / 2 - 0.12, body, ha="center", va="center", color=INK, fontsize=6.6, linespacing=1.15)


def main(out):
    fig, ax = plt.subplots(figsize=(7.6, 3.7), dpi=300)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.17)
    ys = {"c512": 1.5, "E512": 0.0}
    for name, y in ys.items():
        ax.text(-0.12, y + H / 2, name, ha="right", va="center", fontsize=10, weight="bold", color=INK)
        for x, (title, body, kind) in zip(COLS, ROWS[name]):
            box(ax, x, y, title, body, kind)
        for a, b in zip(COLS[:-1], COLS[1:]):
            ax.add_patch(FancyArrowPatch((a + W + 0.04, y + H / 2), (b - 0.04, y + H / 2), arrowstyle="-|>",
                                         mutation_scale=7, color=MID, lw=0.8))
        ax.text(COLS[1], y - 0.2, LOSS[name], ha="left", va="center", fontsize=7.2, color=MID)
    ax.set_xlim(-0.95, COLS[-1] + W + 0.05)
    ax.set_ylim(-0.32, ys["c512"] + H + 0.05)
    ax.axis("off")
    fig.text(0.01, 0.965, "c512 and E512: the same training, different networks", fontsize=10.5, weight="bold",
             color=INK, va="top")
    fig.text(0.01, 0.905, "Orange: only in c512.  Blue: only in E512.  Grey: the same in both.  E512 has no TailCode "
             "and no gauge: its linear map's outputs are the code.", fontsize=7.3, color=MID, va="top")
    fig.text(0.01, 0.025, "Same for both: shifts of 3 voxels and rotations of 3°; batches of an anchor and its 31 nearest "
             "people in the model's own code;\nAdamW at 1e-4 with gradient clip 2.0; 20,000 steps; seeds 42, 1, 2. "
             "E512 drops the prediction term because it reads the map through TailCode's gauge.\n"
             "c512: stage 150.  E512: stage 251 (the autoencoder's encoder, trained by InfoNCE).",
             fontsize=6.6, color=MID, va="bottom", linespacing=1.35)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"c512_vs_e512.{ext}", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
