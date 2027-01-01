"""Stage 322's picture (score.json's saved shares; nothing is re-scored).

    python plot322.py [SCORE.json OUT.png] [--title WORDS]      # writes OUT.png and OUT.csv

Rows: the 16 regions. Columns: what they may link to, the six biomarkers, cognition at the scan and its change afterwards. Below: with
cognition as the outcome and one biomarker in the graph too, whether the left bottom region and the biomarker keep a direct link.
"""
import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage320"), str(HERE.parent / "stage317")]
import graph322 as N  # noqa: E402
from plot317 import BLUE, BRAIN, INK, RAMP, RULE, SOFT, two  # noqa: E402

HEAD = {"amyloid": "Amyloid\nPET", "ab42_40": "Plasma\nAβ42/40", "ptau217": "Plasma\np-tau217", "tau": "Tau\nPET", "nfl": "Plasma\nNfL", "gfap": "Plasma\nGFAP"}
SAY = {"yes, directly": "yes, directly", "yes, but no more than other regions": "yes, but no more than other regions do", "no link found": "no link found", "not read": "cannot be read"}


def percent(x):
    return f"{100 * x:.0f}%"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", nargs="?", default=HERE / "score.json")
    p.add_argument("target", nargs="?", default=HERE / "links.png")
    p.add_argument("--title", default="The 16 regions, biomarkers and later cognition")
    a = p.parse_args()
    score, key = (json.loads(Path(f).read_text()) for f in (a.source, HERE.parent / "stage320" / "homes.json"))
    geo = np.load(HERE.parent / "stage305" / "geo16.npz")["GEO16"]
    v, people = N.verdicts(score), score["people"]
    middle = lambda what, step="end", view="T1": np.median(np.array(score["links"][what][view][step])[:, 0], axis=0)  # noqa: E731, the middle seed decides the rule
    columns = [(HEAD[k], score["markers"][k][0], middle(f"to {k}"), v["markers"][k]["regions"], v["markers"][k]["scanner"]) for k in N.MARKERS]
    later = [r for r in v["later"]["regions"]]
    gone = [r for r in v["cognition"]["T1"] if r not in v["cognition"]["scanner too"]]
    columns += [("Cognition\nat the scan", people["ten scores"], middle("cognition"), v["cognition"]["T1"], gone),
                ("Its change\nafterwards", people["later scores"], middle("later"), later, [r for r in later if not np.median(np.array(score["links"]["later, scanner too"]["T1"]["end"])[:, 0, r]) >= 0.7])]
    at = [i + (0.35 if i > 5 else 0) + (0.12 if i > 6 else 0) for i in range(8)]

    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "text.color": INK})
    size = (15.6, 10.4)
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(0.0125, 0.965, a.title, fontsize=17, fontweight="bold", va="center")
    fig.text(0.0125, 0.931, "Each cell: in what share of 100 random subsets of the people a region keeps a direct link to the thing named above, after age, sex, APOE4 and up to three other regions are "
             "adjusted for\n(middle one of three training seeds). Outlined: linked, that is, in at least 70% of the subsets.", fontsize=10.5, color=SOFT, va="center", linespacing=1.35)

    axis = fig.add_axes([0.185, 0.252, 0.475, 0.572])
    axis.set_xlim(0, 8.5)
    axis.set_ylim(16, 0)
    axis.axis("off")
    frame = axis.get_position()

    def cell(ax, x, y, value, linked, scanner=False):
        ax.add_patch(Rectangle((x + 0.03, y + 0.05), 0.94, 0.90, facecolor=RAMP(0.82 * value), edgecolor=RULE if value < 0.02 else "none", linewidth=0.6))
        if linked:
            ax.add_patch(Rectangle((x + 0.05, y + 0.08), 0.90, 0.84, facecolor="none", edgecolor=INK, linewidth=1.6, linestyle=(0, (3, 2)) if scanner else "-"))
        ax.text(x + 0.5, y + 0.52, two(value), ha="center", va="center", fontsize=9, color="white" if value > 0.62 else INK)

    order, outline = np.argsort(-np.array([np.argwhere(geo == i).mean(0) for i in range(16)])[:, 1]), {k: (geo >= 0).any(k) for k in (0, 2)}
    for x, (words, n, values, linked, scanner) in zip(at, columns):
        axis.text(x + 0.5, -0.78, words, ha="center", va="bottom", fontsize=9.5, linespacing=1.05)
        axis.text(x + 0.5, -0.22, f"{n:,} people", ha="center", va="bottom", fontsize=8.5, color=SOFT)
        for y, i in enumerate(order):
            cell(axis, x, y, values[i], i in linked, i in scanner)
    bold = {i for _, _, _, linked, _ in columns for i in linked}
    for y, i in enumerate(order):
        axis.text(-0.12, y + 0.52, key["place"][i].capitalize(), ha="right", va="center", fontsize=9.5, fontweight="bold" if i in bold else "normal")
        level, tall = frame.y1 - frame.height * (y + 0.5) / 16, 0.0325
        for k, side in enumerate((0, 2)):
            small = fig.add_axes([0.0125 + 0.032 * k, level - tall / 2, tall * size[1] / size[0] * 1.15, tall])
            small.imshow(np.where((geo == i).any(side), 2.0, np.where(outline[side], 1.0, np.nan)).T, origin="lower", cmap=ListedColormap([BRAIN, BLUE]), vmin=1, vmax=2, interpolation="nearest")
            small.axis("off")
    for x, what in zip(at, [*(f"to {k}" for k in N.MARKERS), "cognition", "later"]):  # the same bar, before other regions
        axis.text(x + 0.5, 16.55, f"{int((middle(what, 'before') >= 0.7).sum())} of 16", ha="center", va="center", fontsize=9.5)
    axis.text(-0.12, 16.55, "Linked before other regions\nare adjusted for", ha="right", va="center", fontsize=9.5, linespacing=1.05)
    dashed = any(set(linked) & set(scanner) for _, _, _, linked, scanner in columns)

    # cognition again, with one biomarker in the graph too
    below = fig.add_axes([frame.x0, 0.088, frame.width, frame.height * 2 / 16])
    below.set_xlim(0, 8.5)
    below.set_ylim(2, 0)
    below.axis("off")
    fig.text(0.0125, 0.182, "Outcome: cognition at the scan, with the biomarker of that column in the graph too (only people who have both)", fontsize=10, fontweight="bold", va="center")
    for x, k in zip(at, N.MARKERS):
        m = v["markers"][k]
        for y, name in enumerate(("region with", "marker share")):
            value = float(np.median(m[name]))
            cell(below, x, y, value, value >= 0.7)
        below.text(x + 0.5, 2.12, f"{m['people'][1]} people", ha="center", va="top", fontsize=8.5, color=SOFT)
    for y, words in enumerate(("Left, bottom keeps its link", "The biomarker is linked itself")):
        below.text(-0.12, y + 0.52, words, ha="right", va="center", fontsize=9.5)

    # what to make of it
    x0, b = 0.692, v["later"]
    say = lambda *parts: "\n".join(textwrap.fill(x, 70) for x in parts)  # noqa: E731
    found = lambda planted: "; ".join(f"{percent(float(q))}: found {percent(f)}" for q, f in planted.items())  # noqa: E731
    size_ = f"{100 * min(q * q for q in b['partial']):.0f} to {percent(max(q * q for q in b['partial']))}"
    noisy = b["word"].startswith("yes") and not b["without today's noise"][0]
    notes = [("How far to trust a link", say("Where the answer is known (156 brain measures, 701 people), half of the links went to the right region; of the firmest ones, 35 of 39.")),
             ("How strong must a link be to be found?", say("Made-up causes placed in one region, by the part of the biomarker they explain:", *(
                 f"{N.MARKERS[k][0].upper() + N.MARKERS[k][1:]}, {score['markers'][k][0]} people: {found(v['markers'][k]['planted'])}" for k in N.IN),
                 f"With a biomarker shuffled among people, a region is linked in at most {max(m['shuffled'] for m in v['markers'].values())} of 100 tries.")),
             ("Does the left bottom region predict later cognition?", say(
                 f"In {people['later scores']} people tested again {score['later']['years'][0]:.1f} to {score['later']['years'][4]:.1f} years later: {SAY[b['word']]}. Each region is one number here, learned in other people. "
                 f"This one explains {size_} of the later change that the scores at the scan leave." + (" Noise in those scores could explain it." if noisy else ""),
                 f"Made-up direct effects, by the part they explain: {found(b['planted'])}."))]
    y = 0.812
    for head, words in notes:
        fig.text(x0, y, head, fontsize=10.5, fontweight="bold", va="top")
        fig.text(x0, y - 0.027, words, fontsize=9.5, color=SOFT, va="top", linespacing=1.4)
        y -= 0.027 + 0.0208 * (words.count("\n") + 1) + 0.036
    foot = "\"Left, bottom\" holds most of the left hippocampus, amygdala, entorhinal cortex and temporal pole."
    if 4 in bold:
        assert all(key["structures"][s]["share"][4] > 0.5 for s in ("LeftSupramarginal", "LeftSuperiorTemporal", "LeftMiddleTemporal"))
        foot += " \"Left\" holds most of the left supramarginal, superior temporal and middle temporal gyri."
    if dashed:
        foot += "\nDashed: the link is gone once the scan protocol is also adjusted for, so the scanner could explain it."
    fig.text(0.0125, 0.03, foot, fontsize=9, color=SOFT, va="center", linespacing=1.4)
    fig.savefig(a.target, dpi=180, facecolor="white")

    with open(Path(a.target).with_suffix(".csv"), "w", newline="") as f:
        out = csv.writer(f)
        extra = [f"extra node {i + 1}" for i in range(6)]
        out.writerow(["outcome or question", "view", "seed", "step", *(f"g{i:02d}" for i in range(16)), *extra])
        out.writerow(["", "", "", "place", *key["place"]])
        for what, views in score["links"].items():
            for view, steps in views.items():
                for step in ("before", "end"):
                    for s, share in zip(N.SEEDS, steps[step]):
                        out.writerow([what, view, s, {"before": "before other nodes", "end": "directly"}[step], *share[0]])
    print(a.target)


if __name__ == "__main__":
    main()
