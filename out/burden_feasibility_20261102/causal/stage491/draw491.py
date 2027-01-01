"""Stage 491: graph score beside agreement, one point a network, from the group results.   python draw491.py ANSWER.json OUT.png ["TITLE" ["SUBTITLE"]]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, GREY, LIGHT, HAIR, BLUE, PALE, WHITE = "#191919", "#666666", "#b9b9b9", "#e4e4e4", "#257de0", "#9dc8f7", "#ffffff"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "figure.facecolor": WHITE, "savefig.facecolor": WHITE})
# where a label stands: (dx, dy in points), horizontal alignment
SAYS = {"s": ("new network, its aligned output", (-14, 0), "right"), "n": ("new network, its code", (14, 4), "left"), "c": ("usual network", (-14, 0), "right"), "e": ("autoencoder", (14, 0), "left"),
        "q": ("hand-made fine detail", (14, 6), "left"), "f": ("the same, aligned afterwards\n(the draft's final version)", (14, 0), "left"), "g": ("agnostic fine detail, no alignment (1 copy)", (-6, 17), "left")}


def main(answer, out, title="Graph score beside agreement", sub="400 made-up studies on the brain measures of 272 people no network saw. Large dots: mean of three trained copies (small dots)."):
    v = json.loads(Path(answer).read_text())["networks"]
    fig = plt.figure(figsize=(10.4, 6.4))
    ax = fig.add_axes([.085, .1, .885, .73])
    for k, (text, (dx, dy), ha) in SAYS.items():
        new, x, y = k in "sn", np.array(v[k]["agreement"]), np.array(v[k]["F1"][3])
        ax.scatter(x, y, s=18, color=PALE if new else LIGHT, linewidths=0, zorder=3)
        ax.scatter(x.mean(), y.mean(), s=130 if new else 80, color=BLUE if new else WHITE if k == "g" else GREY, edgecolors=GREY if k == "g" else WHITE, linewidths=1.8, zorder=5)
        ax.annotate(f"{y.mean():.2f}  {text}" if ha == "left" else f"{text}  {y.mean():.2f}", (x.mean(), y.mean()), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=11.5 if new else 10.5, color=INK if new else GREY, zorder=2, bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 1.5})
    every, right = np.concatenate([v[k]["F1"][3] for k in SAYS]), max(np.mean(v[k]["agreement"]) for k in SAYS)
    left = min(np.mean(v[k]["agreement"]) for k in SAYS)
    ax.set(xlim=(left - .06, max(right + .2, .86)), ylim=(.49, .715), yticks=[.5, .55, .6, .65, .7], xlabel="how well the codes of T1 and FLAIR agree", ylabel="graph score (F1): true links found, against false ones")
    ax.grid(axis="y", color=HAIR, lw=1)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    fig.text(.02, .975, title, fontsize=15, fontweight="bold", va="top")
    fig.text(.02, .975 - .42 / 6.4, sub, fontsize=11, color=GREY, va="top", linespacing=1.35)
    fig.savefig(out, dpi=170)
    print("picture:", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
