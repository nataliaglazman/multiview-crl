"""Stage 325's picture: which biomarkers link directly to the brain and to cognition? Draws score.json and rules.txt; nothing is re-scored.

    python plot325.py score.json rules.txt ../stage320/homes.json graph.png      # writes graph.png and graph.csv
"""
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

BLUE, GREY, INK, SOFT, GRID = "#2a78d6", "#a9a8a2", "#1a1a19", "#5c5b57", "#e4e3df"
STEPS = {"alone": "#cddff5", "perhaps": "#7db0ea", "direct": "#1c5cab"}  # one hue, light to dark
KEYS = ["APOE4", "amyloid", "ab42_40", "ptau217", "tau", "nfl", "gfap", "brain", "cognition"]
SAY = dict(zip(KEYS, ("APOE4", "amyloid PET", "Aβ42/40\n(blood)", "p-tau217\n(blood)", "tau PET", "NfL\n(blood)", "GFAP\n(blood)", "brain\n(16 regions)", "cognition")))
AT = dict(zip(KEYS, ((0, 2.0), (1.25, 0.75), (1.25, 3.25), (2.6, 2.0), (4.0, 0.75), (4.0, 3.3), (2.6, 3.95), (5.45, 2.65), (6.25, 0.95))))
ROWS = [4, 5, 3, 6, 1, 2]  # tau PET, NfL, p-tau217, GFAP, amyloid PET, Aβ42/40


def main(score, rules, homes, target):
    report, place = json.load(open(score)), json.load(open(homes))["place"]
    words = json.loads(open(rules).read().split("WORDS ")[1])
    middle = lambda name, key: np.median(np.array([g[key] for g in report["variants"][name]], dtype=float), 0)  # noqa: E731
    links = {}
    for ends in report["variants"]["T1"][0]["links"]:
        links[tuple(map(int, ends.split()))] = [sorted(g["links"][ends][k] for g in report["variants"]["T1"])[1] for k in (0, 1)]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})
    fig = plt.figure(figsize=(17.4, 7.7))
    rows = [["panel", "row", "column", "value", "what"]]
    head = lambda left, text, below: (fig.text(left, 0.838, text, fontsize=12, fontweight="bold", va="bottom"), fig.text(left, 0.83, below, fontsize=9, color=SOFT, va="top", linespacing=1.35))  # noqa: E731

    # 1. the graph
    ax = fig.add_axes([0.012, 0.155, 0.365, 0.6])
    for (a, b), (alone, most) in links.items():
        rows.append(["graph", KEYS[a], KEYS[b], most, "largest p over every set of the others"])
        if most < 0.05:
            (x0, y0), (x1, y1), asked = AT[KEYS[a]], AT[KEYS[b]], b >= 7
            ax.plot([x0, x1], [y0, y1], color=BLUE if asked else GREY, lw=2.8 if asked else 1.6, ls="-" if most < 0.01 else (0, (4, 2.5)), zorder=2 if asked else 1, solid_capstyle="round")
    for k, (x, y) in AT.items():
        asked = k in ("brain", "cognition")
        ax.add_patch(FancyBboxPatch((x - 0.52, y - 0.25), 1.04, 0.5, boxstyle="round,pad=0.03,rounding_size=0.12", fc="#e9f1fb" if asked else "white", ec=BLUE if asked else SOFT, lw=1.6 if asked else 1.1, zorder=3))
        ax.text(x, y, SAY[k], ha="center", va="center", fontsize=9.5, fontweight="bold" if asked else "normal", zorder=4, linespacing=1.15)
    ax.set_xlim(-0.6, 6.85)
    ax.set_ylim(0.2, 4.5)
    ax.axis("off")
    head(0.012, "Direct links", "A line: no combination of the others takes the link away.\nLines have no direction; age and sex are accounted for.")
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=2.8, label="to the brain or to cognition"), Line2D([], [], color=GREY, lw=1.6, label="between biomarkers"),
                       Line2D([], [], color=BLUE, lw=2.8, ls=(0, (4, 2.5)), label="perhaps direct")], loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=3, frameon=False, fontsize=9, handlelength=2.6, columnspacing=1.6)

    # 2. how much of each biomarker the brain codes predict
    ax = fig.add_axes([0.467, 0.155, 0.2, 0.6])
    marks = [("T1", 0, "alone"), ("T1", 1, "beside all the others"), ("one year", 1, "the same, only the 424 people measured within one year")]
    note = {"direct": "direct", "perhaps direct": "perhaps direct", "explained": "explained by ", "cannot tell": "cannot tell", "no link even alone": "no link even alone"}
    by = {6: "p-tau217", 1: "tau PET"}
    for y, m in enumerate(ROWS):
        r = {(name, k): middle(name, "strength")[m, (127 ^ 1 << m) if k else 0] for name, k, _ in marks}
        ax.plot([r["T1", 0], r["T1", 1]], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.plot(r["one year", 1], y + 0.22, "D", ms=5.5, mfc="white", mec=BLUE, mew=1.4, zorder=3)
        ax.plot(r["T1", 0], y, "o", ms=9, mfc="white", mec=SOFT, mew=1.6, zorder=3)
        ax.plot(r["T1", 1], y, "o", ms=9, mfc=BLUE, mec="white", mew=1.2, zorder=4)
        rows += [["r", KEYS[m], label, round(float(r[name, k]), 3), "correlation of a left-out person's value with what the brain codes predict"] for name, k, label in marks]
        w = words["markers"][KEYS[m]]
        ax.text(0.435, y, note[w] + (by.get(m, "") if w == "explained" else ""), va="center", fontsize=9.5, fontweight="bold" if w == "direct" else "normal", clip_on=False)
        if m == 5:
            ax.text(0.435, y + 0.27, "but not within one year", va="center", fontsize=8.8, color=SOFT, clip_on=False)
    ax.axvline(0, color=SOFT, lw=1, zorder=1)
    ax.set_yticks(range(len(ROWS)), [SAY[KEYS[m]].replace("\n", " ") for m in ROWS])
    ax.set_ylim(len(ROWS) - 0.45, -0.55)
    ax.set_xlim(-0.13, 0.42)
    ax.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4], ["−.1", "0", ".1", ".2", ".3", ".4"])
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("correlation (r)", fontsize=9)
    head(0.393, "How well the brain codes predict each biomarker", "For people left out of the fit. Three networks, the middle one.")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=SOFT, mew=1.6, label="alone"), Line2D([], [], marker="o", ls="", ms=9, mfc=BLUE, mec="white", label="beside all the others"),
                       Line2D([], [], marker="D", ls="", ms=5.5, mfc="white", mec=BLUE, mew=1.4, label="the same, all measured within one year (424 people)")], loc="upper left", bbox_to_anchor=(-0.4, -0.1), ncol=3, frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.2)

    # 3. the regions
    ax = fig.add_axes([0.866, 0.155, 0.126, 0.6])
    p = middle("T1", "place")
    side = lambda g: (("left", "middle", "centre", "right").index(place[g].split(",")[0]), g)  # noqa: E731
    order = sorted(range(16), key=side)
    for y, g in enumerate(order):
        for x, m in enumerate(ROWS):
            alone, most = p[m, g]
            state = "direct" if most < 0.01 else "perhaps" if most < 0.05 else "alone" if alone < 0.01 else None
            ax.add_patch(Rectangle((x - 0.44, y - 0.42), 0.88, 0.84, fc=STEPS.get(state, "white"), ec=GRID if state is None else "none", lw=0.8))
            rows += [["regions", f"g{g:02d} {place[g]}", KEYS[m], float(f"{v:.3g}"), what] for v, what in ((alone, "p alone"), (most, "largest p"))]
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(15.6, -0.6)
    ax.set_yticks(range(16), [f"{place[g]}  g{g:02d}" for g in order], fontsize=8.8)
    ax.set_xticks(range(6), ["tau PET", "NfL", "p-tau217", "GFAP", "amyloid", "Aβ42/40"], rotation=40, ha="right", rotation_mode="anchor", fontsize=8.8, color=INK)
    head(0.783, "Where, one region at a time", "Most regions link alone; almost none by itself\nonce the other biomarkers are accounted for.")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=STEPS[k], label=t) for k, t in (("direct", "direct"), ("perhaps", "perhaps"), ("alone", "alone only"))], loc="upper right", bbox_to_anchor=(1.03, -0.135), ncol=3, frameon=False, fontsize=9, handlelength=1.1, handletextpad=0.4, columnspacing=0.9)
    for ax in fig.axes[1:]:
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    n = report["people"]
    fig.text(0.012, 0.95, "Tau PET and NfL link directly to the brain; amyloid does not once tau is accounted for", fontsize=15, fontweight="bold")
    fig.text(0.012, 0.914, f"ADNI, {n['all six biomarkers']} people with all six biomarkers within two years of the scan ({n['and cognition']} with cognition). NfL's link is the shakier one: it is weak in the people measured within one year.", fontsize=10.5, color=SOFT)
    fig.savefig(target, dpi=170, facecolor="white")
    with open(target.rsplit(".", 1)[0] + ".csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
