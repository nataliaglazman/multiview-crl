"""Stage 489: two pictures from the group results.   python draw489.py ANSWER.json FOLDER [TITLES.json]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, GREY, LIGHT, HAIR, BLUE, PALE, WHITE = "#191919", "#666666", "#b9b9b9", "#e4e4e4", "#257de0", "#9dc8f7", "#ffffff"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "figure.facecolor": WHITE, "savefig.facecolor": WHITE})
LD, USUAL = ["q", "qx", "qxa", "qxb", "qx1", "qx2"], ["c", "cx1"]
BIG = ("q", "qx1", "c")
# what each point is called, and where its label stands: text, (dx, dy in points), horizontal alignment
SAYS = {"q": ("LD, as in the draft's graph test", (13, 9), "left"), "qx": ("projected", (13, -21), "left"), "qxa": ("a quarter of the alignment", (0, 27), "center"), "qxb": ("half", (0, 21), "center"), "qx1": ("projected and aligned:\nthe draft's final version", (4, 36), "left"),
        "qx2": ("aligned twice", (-14, -2), "right"), "c": ("usual contrastive (InfoNCE)", (-14, 0), "right"), "cx1": ("usual, projected\nand aligned", (13, 0), "left")}


def heading(fig, title, sub, top=.975):
    fig.text(.02, top, title, fontsize=15, fontweight="bold", va="top")
    fig.text(.02, top - .42 / fig.get_figheight(), sub, fontsize=11, color=GREY, va="top", linespacing=1.35)


def bare(ax):
    [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def steps(a, out, t):
    """Graph score beside agreement, step by step; small dots are the three trained copies."""
    v, fig = a["versions"], plt.figure(figsize=(10.4, 6.6))
    ax = fig.add_axes([.085, .1, .885, .72])
    at = {k: (v[k]["agreement"][0], v[k]["F1"][0]) for k in LD + USUAL}
    for path, colour, pale in ((LD, BLUE, PALE), (USUAL, GREY, LIGHT)):
        ax.plot(*zip(*(at[k] for k in path)), color=colour, lw=2, zorder=2, solid_capstyle="round", solid_joinstyle="round")
        for k in path:
            ax.scatter([at[k][0]] * 3, v[k]["F1"][3], s=16, color=pale, linewidths=0, zorder=3)
            ax.scatter(*at[k], s=130 if k in BIG else 62, color=WHITE if k == "qx" else colour, edgecolors=colour if k == "qx" else WHITE, linewidths=1.8, zorder=5 if k in BIG else 4)
    for k, (text, (dx, dy), ha) in SAYS.items():
        ax.annotate(f"{at[k][1]:.2f}  {text}" if ha != "right" else f"{text}  {at[k][1]:.2f}", at[k], xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=11 if k in BIG else 10.5, color=INK if k in BIG else GREY, fontweight="bold" if k in BIG else "normal", linespacing=1.3, zorder=6)
    ax.set(xlim=(.3, .85), ylim=(.51, .705), yticks=[.55, .6, .65, .7], yticklabels=[".55", ".60", ".65", ".70"], xticks=[.3, .4, .5, .6, .7, .8], xticklabels=[".3", ".4", ".5", ".6", ".7", ".8"], xlabel="how well the codes of T1 and FLAIR agree (R²)", ylabel="how well the true links are found (F1)")
    ax.grid(axis="y", color=HAIR, lw=1)
    bare(ax)
    heading(fig, *t["steps"])
    fig.savefig(out / "steps489.png", dpi=170)


def parts(a, out, t):
    """Each measure before and after the alignment: whole, own part, links found."""
    v, fig = a["versions"], plt.figure(figsize=(12, 5.9))
    names = list(v["qx"]["whole"])
    for i, (k, title, sub) in enumerate((("whole", "The whole measure", "share read from the code (R²)"), ("own part", "Its own part", "share read from the code (R²)"), ("links found", "Its true links", "share found by the graph"))):
        ax = fig.add_axes([.165 + i * .278, .12, .25, .57])
        for j, n in enumerate(names):
            y, before, after = len(names) - 1 - j, v["qx"][k][n], v["qx1"][k][n]
            ax.plot([before, after], [y, y], color=PALE, lw=3, zorder=2, solid_capstyle="butt")
            ax.scatter([before], [y], s=62, color=WHITE, edgecolors=GREY, linewidths=1.8, zorder=3)
            ax.scatter([after], [y], s=80, color=BLUE, edgecolors=WHITE, linewidths=1.5, zorder=4)
            if i == 0:
                ax.text(-.06, y, n, transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK)
        ax.set(xlim=(-.02, 1), ylim=(-.6, len(names) - .4), yticks=[], xticks=[0, .25, .5, .75, 1], xticklabels=["0", ".25", ".5", ".75", "1"])
        ax.grid(axis="x", color=HAIR, lw=1)
        bare(ax)
        ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="bottom")
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=10.5, color=GREY, va="bottom")
    ax = fig.add_axes([.165, .005, .8, .055])
    ax.set(xlim=(0, 100), ylim=(0, 1))
    ax.axis("off")
    ax.scatter([.8], [.5], s=62, color=WHITE, edgecolors=GREY, linewidths=1.8)
    ax.text(2.2, .5, "before the alignment (LD + projection)", va="center", color=GREY, fontsize=10.5)
    ax.scatter([42], [.5], s=80, color=BLUE, edgecolors=WHITE, linewidths=1.5)
    ax.text(43.4, .5, "after it (the draft's final version)", va="center", color=GREY, fontsize=10.5)
    heading(fig, *t["parts"])
    fig.savefig(out / "parts489.png", dpi=170)


if __name__ == "__main__":
    a, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    t = {"steps": ("Graph score beside agreement, step by step", "400 made-up studies on the brain measures of 272 people no network saw, mean of three trained copies (small dots).\nMeasured brain values reach .93."),
         "parts": ("What the alignment takes away, by brain measure", "Own part: what the other six measures can't tell about it. Mean of three trained copies, 272 people no network saw.")}
    if len(sys.argv) > 3:
        t |= json.loads(Path(sys.argv[3]).read_text())
    out.mkdir(parents=True, exist_ok=True)
    steps(a, out, t), parts(a, out, t)
    print("two pictures in", out)
