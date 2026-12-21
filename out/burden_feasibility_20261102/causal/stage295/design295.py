"""Stage 295: a picture of the design (what is run), not of any result.

    python design295.py            writes design295.png beside this file

Every number drawn is from causal/stage295/NOTES.md ("Known before these rules" and "The banks").
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, INK2, RULE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
NEW, KNOWN, EMPTY = "#257de0", "#4d4d4d", "#9a9a9a"

# dose label, where it comes from, sulcal's image effect against burden's (NOTES: sizing)
DOSES = [("× 0.05", "stage 279", "1×"), ("× 0.1", "new", "about 2×"), ("× 0.2", "new", "about 4×"),
         ("× 0.4", "new", "about 8×"), ("× 1", "main bank", "30×")]
# per row: (title, subtitle, question lines, per dose (state, number of codes, caption))
ROWS = [
    ("10 units", "two spare units", ["Q1 · Strength", "From what dose is", "sulcal learned?"],
     [("empty", 10, "0 of 10 learned"), ("new", 10, "10 new runs"), ("new", 10, "10 new runs"),
      ("new", 10, "10 new runs"), ("known", 15, "15 of 15 learned\n(other seeds)")]),
    ("8 units", "matched width", ["Q2 · Room", "Is a part dropped in", "some seeds, and is it", "sulcal or burden?"],
     [("empty", 10, "0 of 10 learned"), ("new", 10, "10 new runs"), ("new", 10, "10 new runs"),
      ("new", 10, "10 new runs"), ("known", 10, "10 of 10 learned;\n4 codes drop burden")]),
]
X0, CELL_W, GAP, CELL_H = 24.0, 13.2, 1.8, 13.4
ROW_TOP = [37.0, 21.0]
STEP = 2.15


def dots(ax, cx, top, state, n):
    rows = n // 5
    for i in range(n):
        x = cx + (i % 5 - 2) * STEP
        y = top - 2.6 - (i // 5) * STEP - (3 - rows) * STEP / 2
        if state == "empty":
            ax.scatter([x], [y], s=62, facecolors=SURFACE, edgecolors=EMPTY, linewidths=1.3, zorder=3)
        else:
            ax.scatter([x], [y], s=62, color=NEW if state == "new" else KNOWN, linewidths=0, zorder=3)


def main():
    fig = plt.figure(figsize=(11, 6.3), dpi=200, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 57.3)
    ax.axis("off")

    ax.text(2, 54.2, "Stage 295: what is run", fontsize=15, fontweight="bold", color=INK, va="center")
    ax.text(2, 51.2, "The same synthetic bank at five strengths of one feature (sulcal width), "
            "each trained at two code widths", fontsize=10.2, color=INK2, va="center")

    ax.text(2, 46.6, "Sulcal strength", fontsize=11, fontweight="bold", color=INK, va="center")
    ax.text(2, 44.3, "(dose)", fontsize=9, color=INK2, va="center")
    ax.text(2, 41.3, "its image effect,\nagainst burden's", fontsize=8.6, color=INK2, va="center", linespacing=1.25)
    for j, (dose, source, effect) in enumerate(DOSES):
        cx = X0 + j * (CELL_W + GAP) + CELL_W / 2
        ax.text(cx, 46.6, dose, fontsize=12.5, fontweight="bold", color=INK, ha="center", va="center")
        ax.text(cx, 44.3, source, fontsize=9, color=INK2, ha="center", va="center")
        ax.text(cx, 41.3, effect, fontsize=9, color=INK2, ha="center", va="center")
    right = X0 + 5 * CELL_W + 4 * GAP
    ax.annotate("", xy=(right, 39.0), xytext=(X0, 39.0), arrowprops=dict(arrowstyle="-|>", color=EMPTY, lw=1.0))

    for (title, sub, question, cells), top in zip(ROWS, ROW_TOP):
        ax.text(2, top - 1.6, title, fontsize=12.5, fontweight="bold", color=INK, va="center")
        ax.text(2, top - 3.9, sub, fontsize=9, color=INK2, va="center")
        for k, line in enumerate(question):
            ax.text(2, top - 6.9 - k * 1.75, line, fontsize=8.8, color=INK, va="center",
                    fontweight="bold" if k == 0 else "normal")
        for j, (state, n, caption) in enumerate(cells):
            x = X0 + j * (CELL_W + GAP)
            ax.add_patch(FancyBboxPatch((x, top - CELL_H), CELL_W, CELL_H, boxstyle="round,pad=0,rounding_size=0.9",
                                        facecolor="#f3f8fe" if state == "new" else SURFACE,
                                        edgecolor=NEW if state == "new" else RULE,
                                        linewidth=1.1 if state == "new" else 0.9, zorder=1))
            dots(ax, x + CELL_W / 2, top, state, n)
            ax.text(x + CELL_W / 2, top - CELL_H + 2.5, caption, fontsize=8.6, color=INK, ha="center", va="center",
                    linespacing=1.25)

    y = 5.2
    for x, state, label in ((24.0, "new", "new run (this stage)"), (45.5, "known", "known: sulcal learned"),
                            (68.5, "empty", "known: sulcal not learned")):
        if state == "empty":
            ax.scatter([x], [y], s=62, facecolors=SURFACE, edgecolors=EMPTY, linewidths=1.3)
        else:
            ax.scatter([x], [y], s=62, color=NEW if state == "new" else KNOWN, linewidths=0)
        ax.text(x + 1.6, y, label, fontsize=9, color=INK, va="center")
    ax.text(2, 5.2, "Each dot is one code", fontsize=9, color=INK, va="center", fontweight="bold")
    ax.text(2, 2.5, "Frozen recipe, 20,000 steps, seeds 6–15. Only sulcal's strength differs between columns. "
            "“Learned”: sulcal's own part is readable from the code.", fontsize=7.9, color=INK2, va="center")
    ax.text(2, 0.9, "60 new runs. One more dose (20 runs) is placed by rule where the line between not learned and "
            "learned falls.", fontsize=7.9, color=INK2, va="center")

    out = Path(__file__).with_name("design295.png")
    fig.savefig(out, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
