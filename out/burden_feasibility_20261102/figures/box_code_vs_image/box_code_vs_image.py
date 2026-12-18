"""The learned per-box code against the plain image, per region, with the repaired readout: each region's own part
(R², best of stage 212's 256 boxes) read from the box's first 64 T1 principal components (no training) and from the
per-box T1-FLAIR InfoNCE code's T1 side (32 units, 160,000 steps, seeds 42, 1, 2; stage 218).
Numbers: stage 257's re-read under the repaired reader W (`causal/stage257/run/score_codes.json`, 1,014 people). Nothing
is recomputed; the reads are checked against the published verdicts V1 (MTL no different, DGM less), which stand.

    python box_code_vs_image.py [OUT_DIR]       (writes box_code_vs_image.png, .pdf and the .csv twin)
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, MID, FAINT, GREY, BLUE = "#222222", "#6b6b6b", "#eeeeee", "#a6a6a6", "#2a78d6"
GROUPS = ("MTL", "DGM", "VENT")
NAMES = {"MTL": "Medial\ntemporal", "DGM": "Deep\ngrey", "VENT": "Ventricles"}
SEEDS = ("s42", "s1", "s2")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": MID,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})


def load():
    s = json.loads((D / "causal/stage257/run/score_codes.json").read_text())
    assert s["subjects"] == 1014, s["subjects"]
    for g, call in (("MTL", "no different"), ("DGM", "less")):
        v = s["verdicts"][f"V1 {g}"]
        assert v["W"] == call and v["outcome"] == "stands", (g, v["W"], v["outcome"])
    sets = s["sets"]
    rows = []
    for g in GROUPS:
        seeds = [sets[k]["reads"]["W"][g] for k in SEEDS]
        rows.append({"group": g, "image": sets["T1"]["reads"]["W"][g], "code_mean": sum(seeds) / 3,
                     **{f"code_{k}": v for k, v in zip(SEEDS, seeds)}})
    return rows


def fmt(v):
    return f"{v:.2f}".replace("0.", ".", 1)


def main(out):
    rows = load()
    for r in rows:
        print(f"{r['group']}: image {r['image']:.3f}, code {r['code_mean']:.3f} "
              f"({', '.join(f'{r[f'code_{k}']:.3f}' for k in SEEDS)})")

    fig, ax = plt.subplots(figsize=(4.0, 3.2), dpi=300)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.73, bottom=0.28)
    w = 0.36
    for i, r in enumerate(rows):
        ax.bar(i - w / 2, r["image"], w, color=GREY, zorder=2)
        ax.bar(i + w / 2, r["code_mean"], w, color=BLUE, zorder=2)
        ax.scatter([i + w / 2] * 3, [r[f"code_{k}"] for k in SEEDS], s=7, color=INK, zorder=3, linewidths=0)
        top = max(r["image"], r["code_mean"], *(r[f"code_{k}"] for k in SEEDS))
        ax.text(i - w / 2, r["image"] + 0.008, fmt(r["image"]), ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.text(i + w / 2, top + 0.008, fmt(r["code_mean"]), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(rows)), [NAMES[r["group"]] for r in rows])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.46)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4], ["0", ".1", ".2", ".3", ".4"])
    ax.set_ylabel("Own-part R² (best box)")
    ax.grid(axis="y", color=FAINT, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [Patch(color=GREY, label="Plain image (64 components per box)"),
               Patch(color=BLUE, label="Learned box code (dots: 3 seeds)")]
    ax.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, fontsize=7.3, handlelength=1.2,
              borderaxespad=0.2)
    fig.text(0.03, 0.965, "Learned box codes help only on the ventricles", fontsize=9.2, color=INK,
             weight="bold", va="top")
    fig.text(0.03, 0.035, "ADNI T1, 1,014 people, fixed readout (stage 257).\n"
             "Own part: what the other regions' FreeSurfer measures don't predict.\n"
             "Code: per-box T1–FLAIR contrastive code, 32 units, 160,000 steps.",
             fontsize=6.3, color=MID, va="bottom")

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"box_code_vs_image.{ext}", facecolor="white")
    with open(out / "box_code_vs_image.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
