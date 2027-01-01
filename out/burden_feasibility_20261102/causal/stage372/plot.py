"""Show all matched-width codes. Label which direction was predicted in each experiment."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def main():
    base = Path(__file__).resolve().parent
    with (base / "by_run.csv").open() as f:
        first = list(csv.DictReader(f))
    with (base / "more/by_run.csv").open() as f:
        more = list(csv.DictReader(f))
    arms = [[("recipe", "Original training"), ("aninfonce", "Learned metric"), ("euc", "Euclidean loss")],
            [("e100", "More frequent batch updates"), ("harm", "Harmonic penalty"), ("tau1", "Higher temperature")]]
    ink, gray, line = "#122F40", "#425F70", "#D6E1E6"
    good, bad = "#00796C", "#B44C25"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Lato", "DejaVu Sans"],
                         "font.size": 11.8, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": gray, "ytick.color": gray, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.6), sharey=True)
    fig.subplots_adjust(left=.089, bottom=.161, right=.971, top=.772, wspace=.17, hspace=.93)
    fig.text(.036, .931, "Do complete codes have higher volume expansion?", weight="bold", size=19)
    fig.text(.036, .891, "50 synthetic models   /   8 outputs per scan   /   1,000 held-out people per model", size=12, color=gray)
    handles = [Line2D([], [], marker=m, markersize=8, color=c, ls="none", label=label)
               for m, c, label in [("o", good, "Complete"), ("X", bad, "Incomplete")]]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.978,.968), fontsize=11.8, frameon=False,
               ncol=2, columnspacing=1, handletextpad=.25)
    low = min(-.05, min(float(r["weakest_r2"]) for r in more + first) - .045)
    high = max(.71, max(float(r["weakest_r2"]) for r in more + first) + .045)
    for i, (row_axes, specs, data, message) in enumerate(zip(
            axes, arms, (first, more),
            ("Initial test    /    We predicted lower expansion for complete models.",
             "Follow-up    /    We predicted higher expansion before scoring 15 more models."))):
        fig.text(.035, .837 - i * .404, message, fontsize=13, color=gray, weight="bold")
        for ax, (key, title) in zip(row_axes, specs):
            rows = [r for r in data if r["method"] == key]
            ax.set_title(title, loc="left", weight="bold", fontsize=12.5, pad=7)
            ax.set_axisbelow(True)
            ax.set_yticks([0., .2, .4, .6])
            ax.set_ylim(low, high)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.grid(axis="y", lw=.7, color=line)
            ax.axhline(.4, color=gray, lw=1, ls=(0, (4, 3)))
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(line)
            ax.tick_params(length=0, pad=6)
            ax.margins(x=.12)
            pos, neg = [], []
            for r in rows:
                ok = int(r["complete"])
                (pos if ok else neg).append(float(r["volume"]))
                ax.scatter(float(r["volume"]), float(r["weakest_r2"]), s=76 if ok else 98,
                           marker="o" if ok else "X", color=good if ok else bad, edgecolor="white",
                           linewidth=.7, alpha=.90, zorder=4)
            wins = sum(p > n for p in pos for n in neg)
            pairs = len(pos) * len(neg)
            note = (f"Higher in {wins} of {pairs} pairs" if pairs else
                    f"All {len(rows)} models " + ("complete" if pos else "incomplete"))
            ax.text(.5, -.255, note, transform=ax.transAxes, ha="center", fontsize=11.8, weight="bold")
    fig.text(.018, .47, "Weakest recovery score (R²)", rotation=90, ha="center", va="center", fontsize=12)
    fig.text(.53, .061, "Mean log₂ volume expansion across T1 and FLAIR", weight="bold", ha="center", fontsize=12)
    fig.text(.5, .021, "Each pair compares a complete model with an incomplete one trained the same way. The dashed line marks the 0.40 recovery threshold.",
             ha="center", fontsize=10.5, color=gray)
    fig.savefig(base / "volume_vs_recovery.png", dpi=135)
    fig.savefig(base / "volume_vs_recovery.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
