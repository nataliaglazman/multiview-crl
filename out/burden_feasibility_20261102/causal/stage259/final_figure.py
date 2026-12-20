"""Stage 259: one figure of the final scoring (written 20 Dec, after rule R259 was read; it re-scores nothing).

    python causal/stage259/final_figure.py        writes final.png and its twin final.csv beside a.json

Per seed and block end, from a.json: the lowest of the four values the rule reads (last own-part direction and
ventricle-burden worst direction, T1 and FLAIR), once with the kernel readout (complete at .40 or more) and once with
the linear readout (holds at .40 or more).
"""

import csv
import json
from pathlib import Path

S = Path(__file__).resolve().parent
SEEDS = range(6, 16)
ENDS = range(20, 201, 20)
LINE = 0.40


def lowest(entry, readout):
    return min(entry[view][readout][i] for view in ("T1", "FLAIR") for i in (0, 1))


def main():
    a = json.loads((S / "a.json").read_text())
    data = {seed: {r: [lowest(a[f"at{end:03d}k_s{seed}"], r) for end in ENDS] for r in ("kernel", "linear")} for seed in SEEDS}
    reference = {seed: {r: lowest(a[f"n2k_s{seed}"], r) for r in ("kernel", "linear")} for seed in SEEDS}
    with open(S / "final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "steps", "subjects", "kernel_lowest", "linear_lowest", "complete", "holds"])
        for seed in SEEDS:
            e = a[f"n2k_s{seed}"]
            w.writerow([seed, 20000, 2000, f"{reference[seed]['kernel']:.4f}", f"{reference[seed]['linear']:.4f}",
                        int(e["holds_kernel"]), int(e["holds_linear"])])
            for i, end in enumerate(ENDS):
                e = a[f"at{end:03d}k_s{seed}"]
                w.writerow([seed, end * 1000, 20000, f"{data[seed]['kernel'][i]:.4f}", f"{data[seed]['linear'][i]:.4f}",
                            int(e["holds_kernel"]), int(e["holds_linear"])])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid, mark, blue, orange = "#191919", "#666666", "#e7e7e7", "#b0b0b0", "#257de0", "#f47230"
    x = list(ENDS)
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.9), sharex=True, sharey=True, facecolor="white")
    for ax, seed in zip(axes.flat, SEEDS):
        for level in (0, 0.2, 0.6, 0.8):
            ax.axhline(level, color=grid, lw=0.8, zorder=1)
        ax.axhline(LINE, color=mark, lw=1.0, zorder=1)
        ends = {}
        for readout, colour in (("linear", orange), ("kernel", blue)):
            y = data[seed][readout]
            ax.plot(x, y, color=colour, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.plot(x[-1], y[-1], "o", ms=7, color=colour, mec="white", mew=1.5, zorder=4)
            ends[readout] = y[-1]
        gap = ends["kernel"] - ends["linear"]
        shift = {"kernel": 0, "linear": 0}
        if abs(gap) < 0.09:  # keep the two end labels apart
            shift = {"kernel": 6 if gap >= 0 else -6, "linear": -6 if gap >= 0 else 6}
        for readout in ("kernel", "linear"):
            text = f"{ends[readout]:.2f}".replace("-0.", "−.").replace("0.", ".", 1)
            ax.annotate(text, (x[-1], ends[readout]), xytext=(8, shift[readout]), textcoords="offset points",
                        va="center", ha="left", color=ink, fontsize=9.5)
        complete = a[f"at200k_s{seed}"]["holds_kernel"]
        ax.set_title(f"seed {seed}", loc="left", fontsize=10.5, color=ink, fontweight="bold", pad=16)
        ax.text(0, 1.03, "complete at 200,000 steps" if complete else "not complete at 200,000 steps",
                transform=ax.transAxes, fontsize=8.5, color=soft, va="bottom")
        ax.set_xlim(0, 200 * 1.2)
        ax.set_ylim(-0.2, 0.9)
        ax.set_xticks(range(0, 201, 40))
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_yticklabels(["0", ".20", ".40", ".60", ".80"])
        ax.tick_params(length=0, labelsize=8.5, labelcolor=soft)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(mark)
    first = axes.flat[0]
    first.annotate("non-linear readout", (120, data[6]["kernel"][5]), xytext=(0, -9), textcoords="offset points",
                   fontsize=8, color=ink, va="top", ha="center")
    first.annotate("linear readout", (120, data[6]["linear"][5]), xytext=(0, 9), textcoords="offset points",
                   fontsize=8, color=ink, va="bottom", ha="center")
    for ax in axes[:, 0]:
        ax.set_ylabel("lowest of the rule's four values (R²)", fontsize=8.5, color=soft)
    for ax in axes[1]:
        ax.set_xlabel("training steps (thousands)", fontsize=8.5, color=soft)
    fig.suptitle("Stage 259: seven of ten 8-unit codes are complete at 200,000 steps on 20,000 subjects", x=0.012, y=0.985,
                 ha="left", fontsize=12.5, color=ink, fontweight="bold")
    fig.text(0.012, 0.935, "Each code is scored at the end of every block of 20,000 steps, on the 1,000 test subjects."
             " A code is complete when the\nnon-linear readout (blue) is at .40 or more (darker line). It holds when"
             " the linear readout (orange) is. Plotted: the lowest\nof the last own-part direction and the"
             " ventricle–burden worst direction, in T1 and FLAIR.", ha="left", va="top", fontsize=8.8, color=soft,
             linespacing=1.35)
    handles = [plt.Line2D([], [], color=blue, lw=2, label="non-linear (kernel) readout: decides"),
               plt.Line2D([], [], color=orange, lw=2, label="linear readout: described")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.995), frameon=False, fontsize=8.8, labelcolor=soft,
               handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=1.2, h_pad=1.6)
    fig.savefig(S / "final.png", dpi=150, facecolor="white")
    print(f"written: {S / 'final.png'} and final.csv")


if __name__ == "__main__":
    main()
