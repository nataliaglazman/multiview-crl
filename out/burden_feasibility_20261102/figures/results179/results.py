"""Stage 179's ADNI result for a reader outside the project: does each region's trained code read its own anatomy
better than a plain summary of the region's voxels?
  top     the 7 region-measure pairs that either code reads at R2 >= .10 (the rule's entries): voxel summary against
          trained code (median of 3 runs, every run a dot), with the difference at the right;
  bottom  every region and measure group, trained code above and voxel summary below on one colour scale, the 7 pairs
          outlined.
Reads stage 179's score.json; nothing is recomputed (the entries' values are checked against A179's).

    python results.py [OUT_DIR]       (writes results.png and results.pdf)
"""

import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, MID, RULE = "#222222", "#7a7a7a", "#d4d4d4"
GREY, ACCENT = "#9a9a9a", "#c2562b"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#f4ddd2", "#e2a184", ACCENT, "#7c3216"])
SEEDS = ("42", "1", "2")
GROUPS = ("GLOBAL", "VENT", "MTL", "THICK", "DGM", "WMH", "ASYM")
NAMES = {"GLOBAL": "whole-brain volumes", "VENT": "ventricles", "MTL": "medial temporal lobe", "THICK": "cortical thickness",
         "DGM": "deep grey matter", "WMH": "white-matter lesions", "ASYM": "left-right asymmetry"}
VMAX = 0.25

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": MID,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})


def lower(read, group):
    return min(read["T1"]["unique"][group], read["FLAIR"]["unique"][group])


def fmt(v, sign=False):
    s = f"{v:+.2f}" if sign else f"{v:.2f}"
    return s.replace("0.", ".", 1).replace("-", "−")


def main(out):
    r = json.loads((D / "causal/stage179/score.json").read_text())
    runs = np.array([[[lower(r["blocks"][s]["trained"][f"g{i:02d}"], g) for g in GROUPS] for i in range(16)]
                     for s in SEEDS])
    trained = np.median(runs, axis=0)
    voxels = np.array([[lower(r["components"][f"GEO16_{i:02d}"], g) for g in GROUPS] for i in range(16)])
    entries = sorted(r["a179"]["entries"], key=lambda e: -e["gain"])
    for e in entries:
        i, j = int(e["parcel"][1:]), GROUPS.index(e["group"])
        assert abs(trained[i, j] - e["block"]) < 1e-9 and abs(voxels[i, j] - e["components"]) < 1e-9, e
    rest = [GROUPS.index(g) for g in ("MTL", "THICK", "DGM", "WMH", "ASYM")]
    print(f"largest read outside whole-brain and ventricles: trained {trained[:, rest].max():.3f}, "
          f"voxels {voxels[:, rest].max():.3f}")

    fig = plt.figure(figsize=(6.8, 6.9), dpi=300)
    fig.patch.set_facecolor("white")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.3, 1.45], hspace=0.5, left=0.25, right=0.90, top=0.90,
                             bottom=0.15)
    upper = outer[0].subgridspec(1, 2, width_ratios=[1, 0.022], wspace=0.03)
    lower_ = outer[1].subgridspec(2, 2, width_ratios=[1, 0.022], hspace=0.3, wspace=0.03)
    a = fig.add_subplot(upper[0, 0])
    h1 = fig.add_subplot(lower_[0, 0])
    h2 = fig.add_subplot(lower_[1, 0], sharex=h1)
    cax = fig.add_subplot(lower_[:, 1])

    # top: the 7 entries
    right = mtransforms.blended_transform_factory(a.transAxes, a.transData)
    for y, e in enumerate(entries):
        i, j = int(e["parcel"][1:]), GROUPS.index(e["group"])
        a.plot([e["components"], e["block"]], [y, y], color=RULE, lw=2.2, zorder=1, solid_capstyle="round")
        a.scatter(e["components"], y, s=26, marker="s", color=GREY, zorder=3, linewidths=0)
        a.scatter(e["block"], y, s=36, color=ACCENT, zorder=4, linewidths=0)
        a.scatter(runs[:, i, j], y + np.array([-0.24, 0.0, 0.24]), s=8, color="white", edgecolor=INK, lw=0.5,
                  zorder=5)
        a.text(1.04, y, fmt(e["gain"], sign=True), transform=right, va="center", ha="left", fontsize=7.5,
               color=INK, fontweight="bold" if e["gain"] > 0 else "normal")
    a.text(1.04, -0.95, "difference", transform=right, va="center", ha="left", fontsize=7, color=MID)
    a.set_yticks(range(len(entries)), [f"region {int(e['parcel'][1:])} · {NAMES[e['group']]}" for e in entries])
    a.tick_params(axis="y", length=0)
    a.set_ylim(len(entries) - 0.4, -1.3)
    a.set_xlim(0, 0.25)
    a.set_xticks([0, 0.1, 0.2], ["0", ".10", ".20"])
    a.set_xlabel("how much of the region-specific part the code predicts (R²)", fontsize=7.5)
    for side in ("top", "right", "left"):
        a.spines[side].set_visible(False)
    a.grid(axis="x", color="#eeeeee", lw=0.6, zorder=0)
    a.set_axisbelow(True)
    a.scatter([], [], s=26, marker="s", color=GREY, label="voxel summary")
    a.scatter([], [], s=36, color=ACCENT, label="trained code (median)")
    a.scatter([], [], s=8, color="white", edgecolor=INK, lw=0.5, label="one training run")
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 0.97), ncol=3, fontsize=7, handletextpad=0.2,
             columnspacing=1.2)
    fig.text(0.02, 0.975, "Does each region's trained code read its own anatomy better than a summary of its voxels?",
             fontsize=8.8, color=INK, ha="left", va="top", fontweight="bold")
    med = r["a179"]["median_gain"]
    a.text(0.0, -0.22, f"Median difference {fmt(med, sign=True)}. The test needed +.05 to call the trained codes "
           "better, so the verdict is “no different”.", transform=a.transAxes, fontsize=7.2, color=INK,
           va="top", ha="left")

    # bottom: every region and group (groups as rows, regions as columns)
    for ax, mat, title in ((h1, trained, "trained code"), (h2, voxels, "voxel summary")):
        im = ax.imshow(np.clip(mat.T, 0, None), cmap=SEQ, vmin=0, vmax=VMAX, aspect="auto", interpolation="nearest")
        for e in entries:
            i, j = int(e["parcel"][1:]), GROUPS.index(e["group"])
            ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, fill=False, edgecolor=INK, lw=0.8))
            v = mat[i, j]
            ax.text(i, j, fmt(v), ha="center", va="center", fontsize=5.4, color="white" if v > 0.15 else INK)
        ax.set_yticks(range(len(GROUPS)), [NAMES[g] for g in GROUPS], fontsize=6.8)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=7.5, color=INK, pad=3, loc="left")
        for side in ax.spines.values():
            side.set_visible(False)
    h1.tick_params(labelbottom=False)
    h2.set_xticks(range(16), [str(i) for i in range(16)], fontsize=6.8)
    h2.set_xlabel("region (0–15)", fontsize=7.2)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.1, 0.2], labels=["0", ".10", ".20"])
    cb.ax.tick_params(labelsize=6.5, length=2, color=MID)
    cb.outline.set_visible(False)
    cb.set_label("R²", fontsize=7)
    top = h1.get_position().y1
    fig.text(0.02, top + 0.03, "What every region's code reads, by measure group (the 7 readable pairs outlined)",
             fontsize=8.8, color=INK, ha="left", va="bottom", fontweight="bold")

    note = ("ADNI, 1,019 people with paired T1 and FLAIR scans at 2 mm. The brain is split into 16 regions without "
            "using labels; each region gets a code of 8 numbers, learned by matching the two scans (3 independent "
            "training runs). Voxel summary: the region's top 64 principal components. Score: how well a code predicts "
            "the part of each FreeSurfer measure group that the other groups do not explain (kernel R², scanner "
            "effects removed, the weaker of the two scans). Untrained codes score about 0. Scanner information left "
            "in the codes: trained .03, voxel summary .05.")
    fig.text(0.02, 0.012, textwrap.fill(note, 150), fontsize=6.1, color=MID, va="bottom", ha="left",
             linespacing=1.35)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"results.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.06)
    print(f"wrote {out / 'results.png'} and .pdf")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
