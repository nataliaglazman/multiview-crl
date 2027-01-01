"""Draws causal graphs as names and arrows: the true graph, then the graph found from each code.   Used by fig_sim.py and fig_adni.py."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "pdf.fonttype": 42, "figure.facecolor": "white", "legend.frameon": False, "figure.dpi": 200})
INK, MISS, WRONG = "#222222", "#9a9a9a", "#C4161C"


def panel(ax, title, names, at, truth, found=None, bend={}, size=12.5):
    """truth: parent by child. found: links without direction, or None for the true graph itself. bend: {(i, j): curve} for lines that would cross a name."""
    ax.set(xlim=(0, 10), ylim=(0, 10)); ax.axis("off"); ax.set_title(title, fontsize=15, pad=8)
    box = [ax.text(*at[n], n, ha="center", va="center", fontsize=size, color=INK, zorder=5, fontweight="bold" if n in ("Treatment", "Outcome") else "normal",
                   bbox=dict(boxstyle="square,pad=.18", fc="white", ec="none")) for n in names]
    ax.figure.canvas.draw()
    def line(i, j, **k):
        ax.add_patch(FancyArrowPatch(at[names[i]], at[names[j]], patchA=box[i].get_bbox_patch(), patchB=box[j].get_bbox_patch(), shrinkA=1, shrinkB=1,
                                     connectionstyle=f"arc3,rad={bend.get((names[i], names[j]), 0) or -bend.get((names[j], names[i]), 0)}", **k))
    t = truth.astype(bool)
    if found is None:
        for i, j in np.argwhere(t): line(i, j, arrowstyle="-|>", mutation_scale=13, color=INK, lw=1.5, zorder=3)
        return
    f = found.astype(bool); true = t | t.T; up = np.triu(np.ones_like(t), 1)
    for i, j in np.argwhere(true & ~f & up): line(i, j, arrowstyle="-", color=MISS, lw=1.4, ls=(0, (3, 3)), zorder=2)
    for i, j in np.argwhere(true & f & up): line(i, j, arrowstyle="-", color=INK, lw=1.7, zorder=3)
    for i, j in np.argwhere(~true & f & up): line(i, j, arrowstyle="-", color=WRONG, lw=1.9, zorder=4)


def key(fig, **k):
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.8, label="Right link"), Line2D([], [], color=MISS, lw=1.6, ls=(0, (3, 3)), label="Missed link"), Line2D([], [], color=WRONG, lw=2, label="False link")],
               loc="lower center", ncol=3, fontsize=13, handlelength=2.4, columnspacing=2.4, **k)
