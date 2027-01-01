"""Stage 320's picture (score.json's saved shares; nothing is re-scored).

    python plot320.py [SCORE.json OUT.png] [--title WORDS]      # writes OUT.png and OUT.csv

Left: of the links the graph finds for FreeSurfer measures, how many go to the region that holds the structure. Right: how often each
region keeps a direct link to cognition.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage317")]
import graph320 as G  # noqa: E402
from plot317 import BLUE, BRAIN, INK, RAMP, RULE, SOFT, two  # noqa: E402

RIGHT, DOOR, WRONG = BLUE, "#d4d4d4", "#ec4647"
CODES = (("R", "Trained\nnetworks"), ("U", "Untrained\nnetworks"), ("P", "Plain\ncomponents"))


HOLDS = {9: ("\"Left, bottom\" holds most of the left hippocampus, amygdala, entorhinal cortex and temporal pole.",
             ("LeftHippocampus", "LeftAmygdala", "LeftEntorhinal", "LeftTemporalPole"))}


def percent(x):
    return f"{100 * x:.0f}%"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", nargs="?", default=HERE / "score.json")
    p.add_argument("target", nargs="?", default=HERE / "links.png")
    p.add_argument("--title", default="Causal discovery with the 16 regions")
    a = p.parse_args()
    score, key = (json.loads(Path(f).read_text()) for f in (a.source, HERE / "homes.json"))
    geo = np.load(HERE.parent / "stage305" / "geo16.npz")["GEO16"]
    v = G.verdicts(score)
    right, wrong = (np.array(score[k], dtype=bool) for k in ("right", "wrong"))
    m = len(right)
    chance = {"right": right.mean(), "door": (~right & ~wrong).mean(), "wrong": wrong.mean()}
    six = np.concatenate([np.array(score["variants"][c]["share"]) for c in ("R", "FLAIR")]) >= 0.99 - 1e-9  # T1 and FLAIR, three seeds
    firm, cognition = six.all(0)[:m], np.where(six.all(0)[m])[0].tolist()
    assert cognition == v["cognition"]["R"], "the link to cognition is not one of the firm ones: the last row would not be about it"
    firm = {"right": int((firm & right).sum()), "door": int((firm & ~right & ~wrong).sum()), "wrong": int((firm & wrong).sum()), "found": int((firm & right).any(1).sum())}
    rows = [("A random link", chance, ""),
            ("Trained networks, before other\nregions are adjusted for", v["links"]["R alone"], None), ("Trained networks", v["links"]["R"], None),
            ("Untrained networks", v["links"]["U"], None), ("Plain components, no network", v["links"]["P"], None),
            ("Trained networks, only links as\nfirm as the one to cognition*", firm, None)]

    plt.rcParams.update({"font.family": "Liberation Sans", "text.color": INK})
    size = (15.6, 8.6)
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(0.0125, 0.958, a.title, fontsize=17, fontweight="bold", va="center")
    fig.text(0.0125, 0.918, f"{score['people']['used']} people. A link is counted when it survives in at least 70% of 100 random subsets of the people, after age, sex, APOE4 and up to three "
             "other regions are adjusted for.", fontsize=10.5, color=SOFT, va="center")

    # known answers
    fig.text(0.0125, 0.845, "Where the answer is known: does a link go to the region that holds the structure?", fontsize=12, fontweight="bold", va="center")
    fig.text(0.0125, 0.813, f"Outcome: one FreeSurfer measure at a time, {m} in all", fontsize=10, color=SOFT, va="center")
    left = fig.add_axes([0.155, 0.255, 0.235, 0.485])
    left.set_xlim(0, 1)
    left.set_ylim(len(rows) - 0.4, -0.6)
    left.axis("off")
    for y, (name, c, note) in enumerate(rows):
        n = c["right"] + c["door"] + c["wrong"]
        at = 0.0
        for what, colour, ink in (("right", RIGHT, "white"), ("door", DOOR, INK), ("wrong", WRONG, "white")):
            wide = c[what] / max(n, 1e-9)
            left.add_patch(Rectangle((at + 0.002, y - 0.24), max(wide - 0.004, 0), 0.48, facecolor=colour, edgecolor="none"))
            if wide >= 0.075:
                left.text(at + wide / 2, y + 0.01, percent(wide), ha="center", va="center", fontsize=9.5, color=ink)
            at += wide
        left.text(-0.03, y, name, ha="right", va="center", fontsize=10, linespacing=1.1, fontweight="bold" if name == "Trained networks" else "normal")
        left.text(1.03, y, note if note is not None else f"{n:,} links; right region\nfound for {c['found']} of {m}", ha="left", va="center", fontsize=8.8, color=SOFT, linespacing=1.15)
    for x, (colour, words) in zip((0.155, 0.255, 0.335), ((RIGHT, "holds the structure"), (DOOR, "next door"), (WRONG, "over 1 cm away"))):
        fig.patches.append(Rectangle((x, 0.762), 0.0085, 0.0155, transform=fig.transFigure, facecolor=colour, edgecolor="none"))
        fig.text(x + 0.0115, 0.7695, words, fontsize=9.2, color=INK, va="center")

    fig.text(0.0125, 0.222, "* Kept in at least 99% of the subsets in all six codes (T1 and FLAIR, three training seeds). This row was chosen after the result was seen.",
             fontsize=9, color=SOFT, va="center")

    # cognition
    x0 = 0.525
    fig.text(x0, 0.845, "Cognition: which regions keep a direct link?", fontsize=12, fontweight="bold", va="center")
    fig.text(x0, 0.813, "Share of the subsets in which the link survives (middle one of three training seeds). Outlined: linked.", fontsize=10, color=SOFT, va="center")
    voxels = np.argwhere(geo >= 0)
    centre = np.array([np.argwhere(geo == i).mean(0) for i in range(16)])
    order, outline = np.argsort(-centre[:, 1]), {k: (geo >= 0).any(k) for k in (0, 2)}
    kept = {c: np.median(np.array(score["variants"][c]["share"])[:, m], axis=0) for c, _ in CODES}
    alone = np.median(np.array(score["variants"]["R"]["explains"])[:, m], axis=0)
    axis = fig.add_axes([x0 + 0.165, 0.092, 0.205, 0.638])
    axis.set_xlim(0, 4.35)
    axis.set_ylim(16, 0)
    axis.axis("off")
    frame = axis.get_position()
    for k, (c, words) in enumerate(CODES):
        axis.text(k + 0.5, -0.2, words, ha="center", va="bottom", fontsize=9.5, linespacing=1.05)
        for y, i in enumerate(order):
            value = kept[c][i]
            axis.add_patch(Rectangle((k + 0.03, y + 0.05), 0.94, 0.90, facecolor=RAMP(0.82 * value), edgecolor=RULE if value < 0.02 else "none", linewidth=0.6))
            if i in v["cognition"][c]:
                axis.add_patch(Rectangle((k + 0.05, y + 0.08), 0.90, 0.84, facecolor="none", edgecolor=INK, linewidth=1.6))
            axis.text(k + 0.5, y + 0.52, two(value), ha="center", va="center", fontsize=9, color="white" if value > 0.62 else INK)
    axis.text(3.85, -0.2, "Explains\nby itself", ha="center", va="bottom", fontsize=9.5, linespacing=1.05, clip_on=False)
    for y, i in enumerate(order):
        axis.text(3.85, y + 0.52, percent(max(alone[i], 0)), ha="center", va="center", fontsize=9, color=SOFT)
        axis.text(-0.12, y + 0.52, key["place"][i].capitalize(), ha="right", va="center", fontsize=9.5, fontweight="bold" if i in v["cognition"]["R"] else "normal")
        middle = frame.y1 - frame.height * (y + 0.5) / 16
        for k, side in enumerate((0, 2)):
            tall = 0.036
            small = fig.add_axes([x0 + 0.032 * k, middle - tall / 2, tall * size[1] / size[0] * 1.15, tall])
            small.imshow(np.where((geo == i).any(side), 2.0, np.where(outline[side], 1.0, np.nan)).T, origin="lower", cmap=ListedColormap([BRAIN, BLUE]), vmin=1, vmax=2, interpolation="nearest")
            small.axis("off")
    assert len(voxels) and len(set(key["place"])) == 16
    every = np.median(np.array(score["variants"]["R"]["together"])[:, m])
    if v["cognition"]["R"] == [9]:
        assert all(key["structures"][s]["share"][9] > 0.5 for s in HOLDS[9][1])
        fig.text(x0, 0.031, HOLDS[9][0], fontsize=9, color=SOFT, va="center")
    fig.text(x0, 0.057, f"\"Explains by itself\": share of cognition, after age, sex and APOE4, that the trained region explains. All 16 together: {percent(every)}.", fontsize=9, color=SOFT, va="center")
    planted = "; ".join(f"{percent(q['part'])}: found {percent(q['found'])}" for q in v["planted"])
    fig.text(0.0125, 0.165, "How strong must a link be to be found?", fontsize=10, fontweight="bold", va="center")
    fig.text(0.0125, 0.105, "Made-up causes placed in one region, by the part of the outcome they explain:\n" + planted + f".\nWith cognition shuffled among people, a region is linked in {v['N']} of {G.SHUFFLES} tries.",
             fontsize=9.5, color=SOFT, va="center", linespacing=1.4)
    fig.savefig(a.target, dpi=180, facecolor="white")

    with open(Path(a.target).with_suffix(".csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["code", "outcome", "what", *(f"g{i:02d}" for i in range(16))])
        out.writerow(["", "", "place", *key["place"]])
        for c, _ in CODES:
            for s, share, r2 in zip(score["variants"][c]["seeds"], score["variants"][c]["share"], score["variants"][c]["explains"]):
                for j, name in enumerate([*score["measures"], "cognition"]):
                    out.writerow([f"{G.SAY[c]}, seed {s}", name, "share of subsets with the link", *share[j]])
                    out.writerow([f"{G.SAY[c]}, seed {s}", name, "explained by itself", *r2[j]])
    print(a.target)


if __name__ == "__main__":
    main()
