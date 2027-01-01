"""Figure of the final score, from result.json alone.  python plot402.py [RESULT_JSON] [OUT_PNG]"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
ROWS = (("plain", "ordinary contrastive", "#257de0"), ("detail", "with local matching", "#f47230"), ("auto", "autoencoder", "#00b894"))


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "aggregate/result.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "result.png"
    whole = json.loads(source.read_text())["whole"]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), dpi=200, facecolor="white", sharex=True, sharey=True)
    fig.subplots_adjust(left=0.19, right=0.975, top=0.70, bottom=0.17, wspace=0.08)
    top = 1.15 * max(max(max(s) for s in whole["by_seed"][k]) for k, _, _ in ROWS)
    table = []
    for size, (ax, name) in enumerate(zip(axes, ("Small structures", "Large structures"))):
        for i, (key, label, colour) in enumerate(ROWS):
            y, runs, middle = len(ROWS) - 1 - i, [s[size] for s in whole["by_seed"][key]], whole["means"][key][size]
            ax.scatter(runs, [y] * len(runs), s=52, color=colour, edgecolor="white", linewidth=1.5, zorder=3)
            ax.plot([middle, middle], [y - 0.27, y + 0.27], color=INK, lw=2, solid_capstyle="round", zorder=2)
            ax.text(middle, y + 0.33, f"{middle:.3f}", ha="center", va="bottom", color=INK, fontsize=9.5)
            table += [(name, label, "run", round(r, 4)) for r in runs] + [(name, label, "median", round(middle, 4))]
        ax.set_title(name, loc="left", color=INK, fontsize=10.5, pad=10)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.axvline(0, color=SOFT, lw=1)
        ax.tick_params(length=0, labelsize=8.5, labelcolor=SOFT)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([label for _, label, _ in ROWS][::-1], fontsize=9.5, color=INK)
    axes[0].set_xlim(0, top)
    axes[0].set_ylim(-0.5, len(ROWS) - 0.2)
    fig.text(0.012, 0.93, "How well each code reads brain structure on ADNI", color=INK, fontsize=13, weight="bold", va="center")
    fig.text(0.012, 0.845, "R² (share of variation explained) in 272 held-out people. Dots are the three training runs, bars their median.", color=SOFT, fontsize=9, va="center")
    fig.savefig(out, facecolor="white")
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([("size", "method", "what", "r2"), *table])


if __name__ == "__main__":
    main()
