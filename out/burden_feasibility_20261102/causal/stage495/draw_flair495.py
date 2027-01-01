"""Stage 495, follow-up: the formula's graph score from T1 alone and from FLAIR alone against alignment.   python draw_flair495.py OUT.png"""
import json
import sys

import draw495 as D
import numpy as np

plt, HERE = D.plt, D.HERE


def main(out):
    extra = json.loads((HERE / "back/extra.json").read_text())
    mine = json.loads((HERE / "back/answer.json").read_text())["versions"]
    flair = json.loads((HERE / "back/flair.json").read_text())["versions"]
    agree = {round(float(k.split()[-1]), 2): q["agreement"] for k, q in extra.items() if isinstance(q, dict) and "agreement" in q and k.startswith("t ")}
    agree |= {.75: float(np.mean(mine["m"]["agreement"])), 1.25: float(np.mean(mine["k"]["agreement"]))}
    fig = plt.figure(figsize=(9.6, 5.2))
    ax = fig.add_axes([.085, .125, .885, .62])
    for how, colour, text, up in (("T1", D.LIGHT, "from the T1 scan alone", 12), ("FLAIR", D.BLUE, "from the FLAIR scan alone", -30)):
        points = sorted((agree[t], flair[f"t{t:g}"][how]["F1"]) for t in (0, .5, .75, 1.25, 2, 3))
        x, y = np.array(points).T
        ax.plot(x, y, color=colour, lw=2.2, marker="o", ms=7, mec=D.WHITE, mew=1.4, zorder=3)
        ax.annotate(f"{text}  {y[0]:.2f}", (x[0], y[0]), xytext=(2, up), textcoords="offset points", va="bottom" if up > 0 else "top", color=D.INK, fontsize=11.5, bbox=dict(facecolor=D.WHITE, edgecolor="none", pad=1.5), zorder=4)
        print(how, [tuple(round(float(v), 3) for v in p) for p in points])
    ax.annotate("both 0.51" if abs(points[-1][1] - .507) < .005 else "", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=D.INK, fontsize=11.5)
    ax.set(xlim=(.22, .93), ylim=(.485, .71), xticks=[.3, .4, .5, .6, .7, .8], yticks=[.5, .55, .6, .65, .7], xlabel="alignment: how well T1 and FLAIR agree", ylabel="graph score (F1)")
    ax.grid(color=D.HAIR, lw=1)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    fig.text(.02, .97, "Alignment costs the graph in the FLAIR scan too", fontsize=15, fontweight="bold", va="top")
    fig.text(.02, .89, "The brain measures are FreeSurfer's, made from T1. So what FLAIR alone tells about them is in both scans,\nand alignment loses some of it. Simple formula without a network, 272 people, 2 mm.", fontsize=11, color=D.GREY, va="top", linespacing=1.35)
    fig.savefig(out, dpi=170)


if __name__ == "__main__":
    main(sys.argv[1])
