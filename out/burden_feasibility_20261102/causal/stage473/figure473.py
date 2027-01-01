"""Make the two rescan and cost curves from the aggregate tables."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from summary473 import HERE, KS, MODELS, MAIN


def figure(rows):
    colors = ("#116D9C", "#C14E23", "#008267")
    ink, muted = "#132D3F", "#435A6B"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": muted,
            "ytick.color": muted,
            "font.family": "DejaVu Sans",
        }
    )
    fig, axs = plt.subplots(3, 2, figsize=(11, 9.15), sharex=True)
    fig.subplots_adjust(left=0.122, right=0.962, bottom=0.125, top=0.801, wspace=0.225, hspace=0.205)
    fig.text(0.055, 0.951, "Removing scan effects from 2 mm codes", weight="bold", fontsize=20)
    fig.text(
        0.056,
        0.916,
        "Each line averages three training runs. Shading marks the two planned comparisons.",
        color=muted,
        fontsize=11,
    )
    handles = [
        Line2D([], [], c=col, marker=shape, ms=5, label=name, lw=2)
        for name, col, shape in zip(MODELS, colors, ("o", "s", "^"))
    ]
    handles += [
        Line2D([], [], ls="--", lw=1.8, c="#65727C", label="Random directions"),
        Line2D([], [], marker="D", markeredgecolor=ink, mfc="white", lw=0, ms=6, label="Random, same variance"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.5, 0.874),
        ncol=5,
        fontsize=10,
        columnspacing=1.9,
    )
    for c, (task, main) in enumerate(MAIN.items()):
        ix = [0, *KS].index(main)
        axs[0, c].set_title(
            ("Head movement  ·  T1", "Scanner change  ·  T1 and FLAIR")[c], fontsize=13, fontweight="bold", pad=12
        )
        for r, metric in enumerate(("shared", "independent", "bias")):
            ax = axs[r, c]
            ax.axvspan(ix - 0.28, ix + 0.28, color="#EAF1F6", zorder=0)
            for i, (model, color) in enumerate(zip(MODELS, colors)):
                tab = {(int(a["k"]), a["removal"]): a for a in rows if a["task"] == task and a["model"] == model}
                v = float(tab[0, "intact"][metric])

                def get(k, method):
                    x = v if k == 0 else float(tab[k, method][metric])
                    return 100 * x / v if r == 0 else x - v

                ks = list(KS) if r != 1 else [main]
                if r != 1:
                    ax.plot(np.arange(6), [get(k, "random") for k in [0, *ks]], lw=1.35, ls="--", c="#65727C")
                else:
                    ax.scatter(
                        ix + 0.115 * (i - 1), get(main, "random"), marker="_", s=80, color="#65727C", zorder=5
                    )
                if r == 0:
                    ax.scatter(
                        ix + 0.09 * (i - 1),
                        get(main, "matched"),
                        s=37,
                        marker="D",
                        ec=color,
                        fc="white",
                        lw=1.4,
                        zorder=6,
                    )
                ax.plot(
                    np.arange(6),
                    [get(k, "learned") for k in [0, *KS]],
                    lw=1.9,
                    c=color,
                    marker=("o", "s", "^")[i],
                    ms=4.8,
                    markeredgewidth=0.35,
                    markeredgecolor="white",
                    zorder=4,
                )
            ax.spines[["left", "right", "top", "bottom"]].set_visible(False)
            ax.grid(axis="y", c="#DFE5E8", lw=0.72)
            ax.tick_params(length=0, pad=5, labelsize=9)
            ax.set_xlim(-0.19, 5.18)
            ax.set_xticks(range(6), [0, *KS])
            if c == 0:
                ax.set_ylabel(
                    (
                        "Shared error\n(% of original)",
                        "Independent anatomy\n(change in R²)",
                        "Simulated bias\n(change in effect)",
                    )[r],
                    fontsize=10,
                    labelpad=12,
                )
            if r == 0:
                ax.set_ylim(0, 108)
                ax.set_yticks([0, 25, 50, 75, 100])
            elif r == 2:
                ax.set_ylim(-0.00045, 0.0107)
                ax.set_yticks([0, 0.0025, 0.005, 0.0075, 0.01])
                ax.set_xlabel("Directions removed per affected scan", labelpad=9)
            if r > 0:
                ax.yaxis.set_major_formatter(
                    FuncFormatter(lambda x, _: "0" if abs(x) < 1e-7 else f"{x:+.4f}".rstrip("0"))
                )
    lo, hi = np.array([ax.get_ylim() for ax in axs[1]]).T
    for ax in axs[1]:
        ax.set_ylim(min(lo), max(hi))
    fig.text(
        0.055,
        0.048,
        "Lower shared error and lower bias are better. Higher anatomical R² is better. Random controls average 32 sets.",
        fontsize=9,
        color=muted,
    )
    fig.text(
        0.055,
        0.026,
        "For nonlinear anatomy, grey marks show four random sets at the planned counts. Only T1 was changed for movement.",
        fontsize=9,
        color=muted,
    )
    fig.savefig(HERE / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    with (HERE / "sweep.csv").open() as f:
        figure(list(csv.DictReader(f)))
