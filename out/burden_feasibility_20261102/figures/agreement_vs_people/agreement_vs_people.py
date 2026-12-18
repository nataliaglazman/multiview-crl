"""Seed agreement on ADNI against the number of training people: the 2 mm 20-unit contrastive recipe trained on half
of ADNI's training people (560, stage 233's H), all of them (1,121, the control CV) and all of them plus 1,565 AMIGO
people (2,686, stage 246's B), every arm three seeds and 20,000 steps.
Agreement (a_new, stage 219): the share of one seed's code that another seed's code predicts, same scan, on the 431
ADNI people no arm trained on. Dot: median of the six ordered seed pairs; bar: their range.
Numbers: stage 246's early read (`causal/stage246/early/score.json`), which holds all three arms. Nothing is
recomputed; the medians are checked against the published rules lines of stages 233 and 246.

    python agreement_vs_people.py [OUT_DIR]       (writes agreement_vs_people.png, .pdf and the .csv twin)
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, MID, FAINT, BLUE = "#222222", "#6b6b6b", "#eeeeee", "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": MID,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})


def load():
    s = json.loads((D / "causal/stage246/early/score.json").read_text())
    arms = s["new"]["arms"]
    assert s["subjects"]["train"] == 1121 and s["subjects"]["new"] == 431, s["subjects"]
    assert sum(s["cohorts"]["rows"].values()) == 2686, s["cohorts"]["rows"]
    people = {"H": 560, "CV": 1121, "B": 2686}
    published = {"H": 0.501, "CV": 0.661, "B": 0.740}  # stage 233 rule N and stage 246 rule A
    rows = []
    for arm in ("H", "CV", "B"):
        a = arms[arm]["a_new"]
        assert a["n"] == 6 and abs(a["median"] - published[arm]) < 0.0006, (arm, a)
        rows.append({"arm": arm, "people": people[arm], "agreement": a["median"], "low": a["min"], "high": a["max"]})
    return rows


def fmt(v):
    return f"{v:.2f}".replace("0.", ".", 1)


def main(out):
    rows = load()
    for r in rows:
        print(f"{r['arm']}: {r['people']:,} people, agreement {r['agreement']:.3f} [{r['low']:.3f}, {r['high']:.3f}]")

    fig, ax = plt.subplots(figsize=(4.0, 3.2), dpi=300)
    fig.subplots_adjust(left=0.15, right=0.95, top=0.81, bottom=0.30)
    x = [r["people"] for r in rows]
    y = [r["agreement"] for r in rows]
    ax.plot(x, y, color=BLUE, lw=1.4, zorder=2)
    for r in rows:
        ax.plot([r["people"]] * 2, [r["low"], r["high"]], color=BLUE, lw=1.0, zorder=2)
        ax.scatter(r["people"], r["agreement"], s=34, color=BLUE, edgecolor="white", linewidths=0.8, zorder=3)
        ax.text(r["people"] * 1.09, r["agreement"], fmt(r["agreement"]), ha="left", va="center", fontsize=8,
                color=INK)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:,}" for v in x])
    ax.minorticks_off()
    ax.set_xlim(430, 3900)
    ax.set_ylim(0.4, 0.8)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8], ["0.4", "0.5", "0.6", "0.7", "0.8"])
    ax.set_xlabel("Training people")
    ax.set_ylabel("Seed agreement")
    ax.grid(axis="y", color=FAINT, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.03, 0.95, "Seeds agree more with more training people", fontsize=9.5, color=INK, weight="bold",
             va="top")
    fig.text(0.03, 0.885, "ADNI, read on 431 people no seed trained on", fontsize=7.5, color=MID, va="top")
    fig.text(0.03, 0.035, "Agreement: share of one seed's code another seed predicts.\n"
             "Dot: median of six seed pairs; bar: their range. All codes trained 20,000 steps.\n"
             "2,686 = ADNI's 1,121 + 1,565 AMIGO people.",
             fontsize=6.3, color=MID, va="bottom")

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"agreement_vs_people.{ext}", facecolor="white")
    with open(out / "agreement_vs_people.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
