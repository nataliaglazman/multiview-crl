"""Stage 326: one picture of rules 1 and 3 and of the preview. Left: how well three codes show the tiny spot, one dot a training run. Right: how much of
the error of a causal estimate the spot causes when the code is all one adjusts for (the preview's studies: spot on minus spot off).

    python causal/stage326/draw_answer326.py       -> course/answer.png and course/answer.csv; nothing is read anew

From run/rule1_s326a40.json, run/rule3_s326a40.json, course/bend.json and course/effect_course.json; codes at step 50,000. An R2 below zero is drawn at zero."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2, RULE, SURFACE, GRAY, ORANGE = "#191919", "#666666", "#d9d9d9", "#ffffff", "#8a8a8a", "#f47230"
HELD, SPOT = 0.40, 3
ROWS = [("Whole brain,\n11 numbers per person", GRAY), ("Whole brain,\n128 numbers per person", GRAY), ("Whole brain, 128 numbers, and\nthe spot's two regions, 8 each", ORANGE)]


def load():
    """Each row's reads of the spot, and per view the error that the spot causes: [mean, low, high]."""
    read = lambda name: json.loads((HERE / name).read_text())
    both = lambda r: r["alike"]["50000"] + r["random"]["50000"]
    spots = [both(read("run/rule1_s326a40.json")["features"]["spot"]["reads"]), both(read("run/rule3_s326a40.json")["features"]["spot"]["reads"]),
             [x[SPOT] for x in read("course/bend.json")["128 units, alike, step 50,000 + pair"]]]
    course = read("course/effect_course.json")
    errors = [course["11 units, alike, step 50,000"], course["128 units, alike, step 50,000"], course["128 units, alike, step 50,000 + pair"]]
    return spots, [{v: e[v]["own"] for v in ("T1", "FLAIR")} for e in errors]


def main():
    spots, errors = load()
    fig = plt.figure(figsize=(11.6, 4.6), dpi=200, facecolor=SURFACE)
    left, right = fig.add_axes([0.235, 0.225, 0.30, 0.5], facecolor=SURFACE), fig.add_axes([0.67, 0.225, 0.27, 0.5], facecolor=SURFACE)
    at, rows = (2, 1, 0), []
    for y, (name, color), x, e in zip(at, ROWS, spots, errors):
        shown, held = np.maximum(np.sort(x), 0), sum(v >= HELD for v in x)
        none = shown.max() < 0.02
        lift = np.linspace(-0.33, 0.33, len(x)) if none else np.zeros(len(x))  # runs that all read zero: fanned out to show each
        left.scatter(shown, y + lift, s=24 if none else 60, color=color, edgecolor=SURFACE, lw=0.5 if none else 0.9, zorder=4, clip_on=False)
        left.text(-0.05, y, name, color=INK, fontsize=10.5, ha="right", va="center", linespacing=1.35)
        left.text(0.845, y, f"{held} of {len(x)}", color=INK, fontsize=11.5, weight="bold", ha="center", va="center")
        for view, dy in (("T1", 0.13), ("FLAIR", -0.13)):
            mean, low, high = e[view]
            right.plot([low, high], [y + dy] * 2, color=color, lw=2, solid_capstyle="round", zorder=3)
            right.plot(mean, y + dy, "o", ms=8, mfc=color, mec=SURFACE, mew=1.2, zorder=4)
            right.text(high + 0.003, y + dy, f"{view} {mean:.3f}", color=INK2, fontsize=9, va="center")
            rows.append([name.replace("\n", " "), f"{held} of {len(x)}", " ".join(f"{v:.3f}" for v in x), view, *(f"{v:.4f}" for v in (mean, low, high))])
    left.axvline(HELD, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=2)
    left.text(HELD, 2.62, "counts as learned", color=INK2, fontsize=9, ha="center", va="bottom")
    left.text(0.845, 2.62, "learned in", color=INK2, fontsize=9, ha="center", va="bottom")
    left.set_xlim(0, 0.78)
    left.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    left.set_xlabel("R² of the spot (worse of T1 and FLAIR)", color=INK2, fontsize=9.5, labelpad=6)
    right.set_xlim(0, 0.092)
    right.set_xticks([0, 0.02, 0.04, 0.06, 0.08], ["0", "0.02", "0.04", "0.06", "0.08"])
    right.set_xlabel("Error the spot causes (true effect: 1)", color=INK2, fontsize=9.5, labelpad=6)
    for ax in (left, right):
        ax.set_ylim(-0.5, 2.5)
        ax.set_yticks([])
        ax.grid(axis="x", color=RULE, lw=0.6, zorder=0)
        ax.tick_params(length=0, labelsize=9.5, labelcolor=INK2, pad=6)
        for side in ax.spines.values():
            side.set_visible(False)
    left.text(0, 2.93, "How well does the code show the spot?", color=INK, fontsize=11.5, weight="bold", va="bottom")
    right.text(0, 2.93, "The error it causes in a causal estimate", color=INK, fontsize=11.5, weight="bold", va="bottom")
    fig.text(0.02, 0.935, TITLE, color=INK, fontsize=15, weight="bold", va="center")
    fig.text(0.02, 0.06, NOTE, color=INK2, fontsize=8.5, va="center", linespacing=1.5)
    out = HERE / "course" / "answer.png"
    fig.savefig(out, facecolor=SURFACE)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([["code", "spot learned in", "R2 of the spot, run by run", "view", "error caused by the spot", "low", "high"], *rows])
    print(out)


TITLE = "A larger whole-brain code still misses the tiny spot; two region codes bring it back"
NOTE = ("Left: each dot is one training run (50,000 steps). Grey: half with batches of look-alikes, half with random ones. Orange: look-alikes; with random batches the regions learn it in 0 of 5.\n"
        "Right: mean and 95% interval over five runs (look-alikes) and 100 simulated studies. A preview: the full test uses all 16 regions, not just these two.")

if __name__ == "__main__":
    main()
