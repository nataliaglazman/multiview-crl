"""Stage 495: alignment against graph score, the formula's line and the networks.   python draw495.py OUT.png"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, GREY, LIGHT, HAIR, BLUE, WHITE = "#191919", "#666666", "#9a9a9a", "#e4e4e4", "#257de0", "#ffffff"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "figure.facecolor": WHITE, "savefig.facecolor": WHITE})


def main(out):
    extra, mine = json.loads((HERE / "back/extra.json").read_text()), json.loads((HERE / "back/answer.json").read_text())
    nets = json.loads((HERE.parent / "stage491/back/answer.json").read_text())["networks"]
    point = lambda q: (float(np.mean(q["agreement"])), float(q["F1"][0]))
    line = sorted([(q["agreement"], q["F1"]) for k, q in extra.items() if "agreement" in q] + [point(q) for k, q in find(mine).items() if k in "km"])
    fig = plt.figure(figsize=(9.6, 5.4))
    ax = fig.add_axes([.085, .12, .885, .66])
    x, y = np.array(line).T
    ax.plot(x, y, color=LIGHT, lw=2, marker="o", ms=5, zorder=3)
    ax.annotate("simple formula without a network,\naligned more and more", (x[0], y[0]), xytext=(-4, 12), textcoords="offset points", color=GREY, va="bottom", linespacing=1.3, bbox=dict(facecolor=WHITE, edgecolor="none", pad=1.5))
    for k, text, place, side in (("n", "new network, its code", (0, 12), "center"), ("s", "new network, its aligned version", (10, 9), "left"), ("c", "usual contrastive network", (-10, -7), "right"), ("e", "autoencoder", (12, 0), "left")):
        a = point(nets[k])
        ax.scatter(*a, s=95, color=BLUE, edgecolors=WHITE, linewidths=1.8, zorder=5)
        ax.annotate(f"{text}  {a[1]:.2f}", a, xytext=place, textcoords="offset points", ha=side, va="center" if side != "center" else "bottom", color=INK, fontsize=11.5, bbox=dict(facecolor=WHITE, edgecolor="none", pad=1.5), zorder=4)
    ax.set(xlim=(.22, .9), ylim=(.485, .725), xticks=[.3, .4, .5, .6, .7, .8], yticks=[.5, .55, .6, .65, .7], xlabel="alignment: how well T1 and FLAIR agree", ylabel="graph score (F1)")
    ax.grid(color=HAIR, lw=1)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    fig.text(.02, .97, "More alignment costs graph accuracy, even without a network", fontsize=15, fontweight="bold", va="top")
    fig.text(.02, .895, "272 people nobody trained on, scans at 2 mm. Measured brain values score 0.93.\nThe new network's lead over the formula is within the margin of error.", fontsize=11, color=GREY, va="top", linespacing=1.35)
    fig.savefig(out, dpi=170)
    print("picture:", out, [tuple(round(v, 3) for v in q) for q in line])


def find(d):
    return next(q for q in d.values() if isinstance(q, dict) and "k" in q and "m" in q)


if __name__ == "__main__":
    main(sys.argv[1])
