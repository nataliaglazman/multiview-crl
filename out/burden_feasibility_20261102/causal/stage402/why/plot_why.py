"""One figure of the main ADNI results, from the saved group results.  python plot_why.py SEED [OUT_PNG]"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, SOFT, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#8f8f8f"


def quiet(ax, axis):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.tick_params(axis=axis, labelcolor=SOFT, labelsize=8.5)
    ax.grid(axis=axis, color=GRID, lw=1)
    ax.set_axisbelow(True)


def bars(ax, rows, colours):
    """Horizontal bars from zero, the value beside each end."""
    top = max(v for _, v in rows)
    for i, ((_, v), c) in enumerate(zip(rows, colours)):
        y = len(rows) - 1 - i
        ax.barh(y, v, height=0.3, color=c, linewidth=0)
        ax.text(v + 0.02 * top, y, f"{v:.2f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _ in rows][::-1], color=INK, fontsize=9)
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_xlim(0, 1.18 * top)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    quiet(ax, "x")


def title(fig, x, text):
    fig.text(x, 0.735, text, color=INK, fontsize=10, va="bottom", ha="left", linespacing=1.35)


def main():
    seed = int(sys.argv[1])
    out = Path(sys.argv[2] if len(sys.argv) > 2 else HERE / "why.png")
    g, r = (json.loads((HERE / f"s{seed}/{n}.json").read_text()) for n in ("gpu", "read"))
    r2, steps = r["whole"]["r2"], sorted(r["whole"]["when"], key=int)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]})
    fig = plt.figure(figsize=(13.4, 4.1), dpi=200, facecolor="white")

    says = [("ordinary contrastive code", r2[f"plain_{steps[-1]}"][0]), ("exact answers, spots of 1 and 2 mm", r2["answers"][0]),
            ("same, spots of 3 and 6 mm", r2["answers_3_and_6mm"][0]), ("same, spots of 12 mm", r2["answers_12mm"][0])]
    bars(fig.add_axes((0.182, 0.13, 0.11, 0.56)), says, [BLUE, ORANGE, ORANGE, ORANGE])
    title(fig, 0.012, "1. Even the exact answers to the local task say\\nlittle about brain structure (R², small structures)".replace("\\n", "\n"))

    t, two = g["thirds"], g["at_2mm"]
    agree = [("1 mm scans, best lined-up third", t["best"][-1]), ("1 mm scans, worst lined-up third", t["worst"][-1]),
             ("2 mm scans, lined up", two["aligned_2mm_in_6mm"]["new"][-1]), ("2 mm scans, as stored", two["stored_2mm_in_6mm"]["new"][-1])]
    bars(fig.add_axes((0.508, 0.13, 0.12, 0.56)), agree, [GREY] * 4)
    title(fig, 0.345, "2. T1 and FLAIR hardly agree on them unless\nlined up (share of variation, new people)")

    ax = fig.add_axes((0.725, 0.13, 0.2, 0.56))
    lines = {}
    for name, key, c in (("ordinary", "plain", BLUE), ("with local\nmatching", "local", ORANGE)):
        y = lines[name] = [r2[f"{key}_{s}"][0] for s in steps]
        ax.plot([int(s) for s in steps], y, color=c, lw=2, marker="o", ms=6.5, mec="white", mew=1.5, solid_capstyle="round", clip_on=False)
        ax.annotate(f"{name}\n{y[-1]:.2f}", (int(steps[-1]), y[-1]), xytext=(9, 0), textcoords="offset points", va="center", color=INK, fontsize=9, annotation_clip=False)
    ax.set_ylim(0.12, 0.21)
    ax.set_yticks([0.12, 0.14, 0.16, 0.18, 0.20])
    ax.set_xticks([2000, 6000, 10000, 14000, 20000])
    ax.set_xticklabels(["2,000", "6,000", "10,000", "14,000", "20,000"])
    quiet(ax, "both")
    title(fig, 0.695, "3. The network learned its training people by heart\nand lost anatomy (R², small structures, by step)")
    fig.text(0.012, 0.94, "Why local matching does not work on ADNI", color=INK, fontsize=13, weight="bold", va="center")
    fig.savefig(out, facecolor="white")
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("panel", "row", "value"))
        w.writerows([("1 reading of small structures", k, round(v, 4)) for k, v in says] + [("2 agreement of T1 and FLAIR", k, round(v, 4)) for k, v in agree])
        w.writerows([("3 reading of small structures, " + k.replace(chr(10), " "), s, round(v, 4)) for k, y in lines.items() for s, v in zip(steps, y)])


if __name__ == "__main__":
    main()
