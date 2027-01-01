"""Stage 494: the graph score when only the region detail, or only the general pattern, goes through the alignment.   python draw494.py ANSWER.json OUT.png ["TITLE" ["SUBTITLE"]]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, GREY, LIGHT, HAIR, BLUE, PALE, WHITE = "#191919", "#666666", "#b9b9b9", "#e4e4e4", "#257de0", "#9dc8f7", "#ffffff"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "figure.facecolor": WHITE, "savefig.facecolor": WHITE})
ROWS = (("x0 + x0", "nothing aligned"), ("x2 + x0", "only the general pattern aligned"), ("x0 + x2", "only the region detail aligned"), ("x2 + x2", "both aligned"))


def main(answer, out, title="Which part of the brain reading costs the graph its score?", sub=""):
    v = json.loads(Path(answer).read_text())["mixtures"]
    fig = plt.figure(figsize=(10.4, 4.4))
    ax = fig.add_axes([.3, .13, .66, .59])
    for i, (k, text) in enumerate(ROWS):
        y, x = len(ROWS) - 1 - i, np.array(v[k])
        hit = "x2" == k.split(" + ")[1]  # the region detail went through the alignment
        ax.scatter(x, [y] * len(x), s=20, color=PALE if hit else LIGHT, linewidths=0, zorder=3)
        ax.scatter(x.mean(), y, s=130, color=BLUE if hit else GREY, edgecolors=WHITE, linewidths=1.8, zorder=5)
        ax.annotate(f"{x.mean():.2f}", (x.max(), y), xytext=(12, 0), textcoords="offset points", va="center", fontsize=12, color=INK)
        ax.text(-.02, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK, fontsize=11.5)
    ax.set(ylim=(-.6, len(ROWS) - .4), yticks=[], xlim=(.55, .7), xticks=[.55, .6, .65, .7], xlabel="graph score (F1)")
    ax.grid(axis="x", color=HAIR, lw=1)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    fig.text(.02, .965, title, fontsize=15, fontweight="bold", va="top")
    fig.text(.02, .965 - .42 / 4.4, sub, fontsize=11, color=GREY, va="top", linespacing=1.35)
    fig.savefig(out, dpi=170)
    print("picture:", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
