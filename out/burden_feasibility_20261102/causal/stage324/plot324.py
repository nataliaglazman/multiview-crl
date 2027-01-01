"""Stage 324's picture: within one head, does the side with more tau (or amyloid) PET hold less cortex? Draws score.json; nothing is re-scored.

    python plot324.py score.json sides.png      # writes sides.png and sides.csv
"""
import csv
import json
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CODES, REFERENCE, INK, SOFT, GRID = "#2a78d6", "#8a8984", "#1a1a19", "#5c5b57", "#e4e3df"
PAIRS = ("Front", "Side (upper and middle temporal)", "Top front", "Bottom (entorhinal, temporal pole)", "Top back")
ORDER = (3, 1, 4, 0, 2)  # by FreeSurfer's place in the disease, not by the result: temporal pairs first, then back, front


def main(source, target):
    report = json.load(open(source))
    v, n = report["variants"], report["people"]
    get = lambda name, group, link: v[name]["together"]["groups"][group][link]  # noqa: E731
    both = lambda group, link: [get("T1", group, link), get("FreeSurfer", group, link)]  # noqa: E731
    pair = lambda i: [{"link": x["pairs"][i], "low": x["pair intervals"][i][0], "high": x["pair intervals"][i][1]} for x in both("tau", "tau")]  # noqa: E731
    panels = [
        ("Tau, place by place", [("All five pairs", both("tau", "tau"), True)] + [(PAIRS[i], pair(i), False) for i in ORDER]),
        ("Tau or amyloid?", [("Tau", both("both", "tau"), False), ("Amyloid", both("both", "amyloid"), False), ("Tau, amyloid accounted for", both("both", "tau beside amyloid"), False),
                             ("Amyloid, tau accounted for", both("both", "amyloid beside tau"), False), (f"Tau, {n['with amyloid']} people with amyloid", both("with amyloid", "tau"), False),
                             (f"Tau, {n['without amyloid']} people without amyloid", both("without amyloid", "tau"), False)]),
        ("Which code shows it? (tau)", [("Trained, T1 (the test)", [get("T1", "tau", "tau")], True), ("Trained, FLAIR", [get("FLAIR", "tau", "tau")], False),
                                            ("Trained, T1, without FreeSurfer's help", [get("no FreeSurfer", "tau", "tau")], False), ("Plain components, no training", [get("plain components", "tau", "tau")], False),
                                            ("Same networks, untrained", [get("untrained", "tau", "tau")], False)])]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.3), gridspec_kw={"wspace": 0.98, "left": 0.155, "right": 0.985, "top": 0.74, "bottom": 0.2})
    rows = []
    for ax, (title, lines) in zip(axes, panels):
        for y, (name, values, bold) in enumerate(lines):
            for k, x in enumerate(values):
                at, colour = y + (0.17 if k else -0.13 if len(values) > 1 else 0), REFERENCE if k else CODES
                ax.plot([x["low"], x["high"]], [at, at], color=colour, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(x["link"], at, "o", ms=8.5, mfc="white" if k else colour, mec=colour, mew=1.8, zorder=3)
                rows.append([title, name, "FreeSurfer's volumes" if k else "regional codes", x["link"], x["low"], x["high"]])
                if not k:
                    word = "0.00" if abs(x["link"]) < 0.005 else f"{x['link']:+.2f}".replace("-", "−")
                    ax.annotate(word, (x["link"], at), xytext=(0, 7.5), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK, fontweight="bold" if bold else "normal",
                                bbox={"boxstyle": "square,pad=0.12", "fc": "white", "ec": "none"}, zorder=2.5)
        ax.axvline(0, color=SOFT, lw=1, zorder=1)
        ax.set_yticks(range(len(lines)), [n for n, _, _ in lines])
        for label, (_, _, bold) in zip(ax.get_yticklabels(), lines):
            label.set_fontweight("bold" if bold else "normal")
        ax.set_ylim(len(lines) - 0.4, -0.65)
        ax.set_xlim(-0.16, 0.62)
        ax.set_xticks([0, 0.2, 0.4, 0.6], ["0", ".2", ".4", ".6"])
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=10, color=INK)
        ax.set_xlabel("link (0 = none)", fontsize=9)
    if len(panels[0][1]) > 1:
        axes[0].axhline(0.42, color=GRID, lw=1.2, zorder=0)
    handles = [plt.Line2D([], [], color=CODES, marker="o", ms=8, lw=2, label="read from the regional codes"), plt.Line2D([], [], color=REFERENCE, marker="o", mfc="white", mew=1.8, ms=8, lw=2, label="FreeSurfer's own volumes, for comparison")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.895), ncol=2, frameon=False, fontsize=10, handlelength=2.2, columnspacing=2.4)
    fig.text(0.013, 0.945, "The side of the head with more tau holds less cortex. Amyloid's smaller link goes once tau is accounted for.", fontsize=14.5, fontweight="bold", color=INK)
    note = (f"Link: how closely “more tau on the left than on the right” goes with “less cortex on the left than on the right” in the same head (correlation given age, sex, APOE4 and overall tau or amyloid). "
            f"Lines: 95% intervals. Tau: {n['tau']} people ({n['tau and FreeSurfer']} for FreeSurfer's volumes); with amyloid PET as well: {n['both']}. Five left-right pairs of regions, three networks averaged. "
            "The codes' cortex numbers were learned from FreeSurfer in other people, except where it says without FreeSurfer's help.")
    fig.text(0.013, 0.018, "\n".join(textwrap.wrap(note, 205)), fontsize=8.6, color=SOFT, va="bottom", linespacing=1.45)
    fig.savefig(target, dpi=170, facecolor="white")
    with open(target.replace(".png", ".csv"), "w", newline="") as f:
        csv.writer(f).writerows([["panel", "row", "source", "link", "low", "high"], *rows])


if __name__ == "__main__":
    main(*sys.argv[1:3])
