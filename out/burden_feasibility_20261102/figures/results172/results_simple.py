"""Stage 172's result for a reader outside the project: two panels in plain language.
  left   how many of the 57 region-specific features the model captures, averaging readout against position-aware
         readout, after shorter and longer training (every seed a dot);
  right  how much of the lesion's size the lesion region's code captures, as a share of what that region's image shows.
Reads stage 172's score.json and stage 151's step A; nothing is recomputed.

    python results_simple.py [OUT_DIR]       (writes results_simple.png and results_simple.pdf)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, MID = "#222222", "#7a7a7a"
GREY, ACCENT = "#9a9a9a", "#c2562b"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": MID,
                     "xtick.color": INK, "ytick.color": MID, "axes.labelcolor": INK})


def main(out):
    r = json.loads((D / "causal/stage172/score.json").read_text())
    sa = json.loads((D / "causal/stage151/geometric/step_a.json").read_text())
    seeds = list(r["arms"]["b80"])
    arms = (("b80", "averaging", GREY), ("d80", "position-aware", ACCENT))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9), dpi=300, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.patch.set_facecolor("white")

    # left: features captured, shorter and longer training
    groups = (("held_40000_n", "shorter training"), ("held_n", "twice as long"))
    width = 0.34
    for gi, (key, gname) in enumerate(groups):
        for ai, (arm, name, color) in enumerate(arms):
            vals = [r["arms"][arm][s][key] for s in seeds]
            x = gi + (ai - 0.5) * (width + 0.04)
            a1.bar(x, np.median(vals), width, color=color, alpha=0.9, zorder=2,
                   label=name if gi == 0 else None)
            a1.scatter(x + np.linspace(-0.09, 0.09, len(vals)), vals, s=9, color="white", edgecolor=INK, lw=0.5,
                       zorder=3)
            a1.text(x, max(vals) + 1.2, f"{int(np.median(vals))}", ha="center", va="bottom", fontsize=7.5,
                    color=color if arm == "d80" else MID, fontweight="bold" if arm == "d80" else "normal")
    a1.axhline(57, color=MID, lw=0.6, ls=(0, (3, 2)), zorder=1)
    a1.text(1.62, 57.6, "all 57", fontsize=7, color=MID, ha="right", va="bottom")
    a1.set_xticks([0, 1], [g for _, g in groups])
    a1.tick_params(axis="x", length=0)
    a1.set_ylim(0, 74)
    a1.set_yticks([0, 20, 40, 57])
    a1.set_ylabel("features captured (of 57)")
    a1.set_title("Does each brain region's code capture\nwhat that region shows?", fontsize=8.5, color=INK,
                 loc="left", pad=6)
    a1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7.5, title="how a region is "
              "summarised", title_fontsize=7, alignment="left")
    for side in ("top", "right"):
        a1.spines[side].set_visible(False)

    # right: the lesion region
    for i, (arm, name, color) in enumerate(arms):
        vals = []
        for s in seeds:
            reads = r["arms"][arm][s]["reads"]["trained"]["g09|burden"]
            vals.append(min(reads[v] / sa["regions"]["g09"][v]["unique"]["burden"] for v in ("T1", "FLAIR")))
        a2.bar(i, max(np.median(vals), 0), 0.55, color=color, alpha=0.9, zorder=2)
        a2.scatter(i + np.linspace(-0.13, 0.13, len(vals)), np.clip(vals, 0, None), s=9, color="white",
                   edgecolor=INK, lw=0.5, zorder=3)
        a2.text(i, max(max(vals), 0) + 0.04, f"{np.median(vals):.0%}", ha="center", va="bottom", fontsize=7.5,
                color=color if arm == "d80" else MID, fontweight="bold" if arm == "d80" else "normal")
    a2.set_xticks([0, 1], [n for _, n, _ in arms])
    a2.tick_params(axis="x", length=0)
    a2.set_ylim(0, 1.08)
    a2.set_yticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
    a2.set_ylabel("lesion size captured\n(share of what the image shows)")
    a2.set_title("The small lesion inside one region", fontsize=8.5, color=INK, loc="left", pad=6)
    for side in ("top", "right"):
        a2.spines[side].set_visible(False)

    fig.text(0.01, -0.04, "Simulated paired T1/FLAIR brain scans with known anatomy; the brain split into 16 regions "
             "without using any labels; one small code per region, learned by matching the two scans.\nSame model "
             "and training in both; only how a region's features are summarised differs. Dots: 5 independent runs.",
             fontsize=6.5, color=MID, va="top")
    fig.tight_layout(w_pad=3)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"results_simple.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.05)
    print(f"wrote {out / 'results_simple.png'} and .pdf")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
