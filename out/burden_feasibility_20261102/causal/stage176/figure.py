"""Stage 176's figures, drawn from out/maps.npz and out/score.json. Draws only: nothing is re-scored.

    python figure.py [--out DIR] [--axial 46 --coronal 40 --sagittal 62]

Writes, into DIR (default out/figures):
- {variable}_{view}.png, one per variable and view. Top row: the group-mean decoded scan (refit decoder on the
  contrastive code, seed 42) before and after the shift. Rows 2-4: the exact decoded shift for C and A (seed 42) and
  the image's own map (voxelwise regression), each in scan intensity units per change (left) and in units of its
  permutation null's voxel SD (right). Raw maps share one colour scale per figure, as do the null-SD maps.
- scores.png and its twin scores.csv: cross-half agreement r_x per seed, arm and view against the null's 95% point,
  the image's own cross-half agreement c_x and its square root (the bound for a noise-free map).

Volumes are 96^3 at 2 mm; axis 0 runs left-right, axis 1 back-front, axis 2 down-up.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
VARIABLES = ("age", "sex", "mmse", "nfl", "ptau217")
VIEWS = ("t1", "flair")
ARMS = ("C", "A")
ARM_NAME = {"C": "contrastive", "A": "autoencoder"}
ARM_COLOUR = {"C": "#257de0", "A": "#f47230"}
NAME = {"age": "age", "sex": "sex", "mmse": "MMSE", "nfl": "log NfL", "ptau217": "log p-tau217"}
CHANGE = {"age": "+5 years", "sex": "male − female", "mmse": "−3 points", "nfl": "+1 SD", "ptau217": "+1 SD"}
COVARIATE = {"age": "age", "male": "sex", "education": "education", "apoe4": "APOE4"}
PLANES = ("axial", "coronal", "sagittal")
AXIS = {"sagittal": 0, "coronal": 1, "axial": 2}


def cut(volume, plane, index):
    return np.take(volume, index, axis=AXIS[plane]).astype(float)


def panel(ax, image, brain, cmap, low, high):
    colours = plt.get_cmap(cmap).copy()
    colours.set_bad("black")
    ax.imshow(np.ma.masked_where(~brain, image).T, cmap=colours, vmin=low, vmax=high, origin="lower",
              interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def limit(values, q=99.5):
    return float(np.percentile(np.abs(np.concatenate(values)), q)) or 1.0


def cell_line(score, x, label, view):
    c = score["cells"][x][label][view]
    return f"r_x {c['r']:.2f} (null 95% {c['null_q95']:.2f})\n10-fold partial R² {c['partial']['r2']:.3f}"


def map_figure(maps, score, x, view, slices, out):
    brain3 = maps[f"mask_{view}"] > 0
    brains = {p: cut(brain3, p, slices[p]) > 0 for p in PLANES}
    rows = [("C", maps[f"dec_C_{x}_{view}"], maps[f"decsd_C_{x}_{view}"]),
            ("A", maps[f"dec_A_{x}_{view}"], maps[f"decsd_A_{x}_{view}"]),
            ("image", maps[f"vox_{x}_{view}"], maps[f"voxsd_{x}_{view}"])]
    raw, scaled = [], []
    for _, m, sd in rows:
        m, sd = m.astype(float), sd.astype(float)
        raw.append(m[brain3])
        scaled.append(m[brain3] / np.where(sd[brain3] > 0, sd[brain3], np.inf))
    raw_lim, z_lim = limit(raw), limit(scaled)

    fig = plt.figure(figsize=(13.2, 9.4))
    grid = fig.add_gridspec(4, 8, width_ratios=[1, 1, 1, 0.42, 1, 1, 1, 0.3], left=0.19, right=0.985, top=0.83,
                            bottom=0.02, wspace=0.03, hspace=0.07)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in (0, 1, 2, 4, 5, 6)] for r in range(4)])
    bars = {2: grid[1:, 3], 5: grid[1:, 7]}
    before = maps[f"ref_C_{view}"].astype(float)
    after = before + maps[f"dec_C_{x}_{view}"].astype(float)
    low, high = np.percentile(before[brain3], [1, 99])
    for j, p in enumerate(PLANES):
        panel(axes[0, j], cut(before, p, slices[p]), brains[p], "gray", low, high)
        panel(axes[0, 3 + j], cut(after, p, slices[p]), brains[p], "gray", low, high)
        axes[0, j].set_title(f"before, {p} {slices[p]}", fontsize=8.5)
        axes[0, 3 + j].set_title(f"after, {p} {slices[p]}", fontsize=8.5)
    axes[0, 0].set_ylabel("group-mean decoded\nscan (C, seed 42)", rotation=0, ha="right", va="center", fontsize=9,
                          labelpad=10)
    for r, (who, m, sd) in enumerate(rows, start=1):
        m, sd = m.astype(float), sd.astype(float)
        z = np.where(sd > 0, m / np.where(sd > 0, sd, 1), 0)
        for j, p in enumerate(PLANES):
            panel(axes[r, j], cut(m, p, slices[p]), brains[p], "RdBu_r", -raw_lim, raw_lim)
            panel(axes[r, 3 + j], cut(z, p, slices[p]), brains[p], "RdBu_r", -z_lim, z_lim)
        if who == "image":
            ceiling = score["ceiling"][x][view]["r"]
            label = (f"the image's own map\n(voxelwise regression)\nown cross-half {ceiling:.2f}, "
                     f"√ {np.sqrt(max(ceiling, 0)):.2f}")
        else:
            label = f"{ARM_NAME[who]} code,\ndecoded (seed 42)\n" + cell_line(score, x, f"{who}_s42", view)
        axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9, labelpad=10)
    axes[1, 1].set_title("in scan intensity per change", fontsize=9)
    axes[1, 4].set_title("in units of the null's voxel SD", fontsize=9)
    for col, lim, unit in ((2, raw_lim, "intensity"), (5, z_lim, "null SD")):
        slot = fig.add_subplot(bars[col])
        slot.axis("off")
        bar_ax = slot.inset_axes([0.08, 0.0, 0.16 if col == 2 else 0.22, 1.0])
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-lim, lim), cmap="RdBu_r"), cax=bar_ax)
        bar.ax.tick_params(labelsize=7)
        bar.set_label(unit, fontsize=7.5)
        bar.ax.yaxis.set_label_position("right")
    v = score["variables"][x]
    adjust = ", ".join(COVARIATE.get(a, a) for a in v["adjust"])
    fig.suptitle(f"Stage 176, {view.upper()}: {NAME[x]} {CHANGE[x]} at fixed {adjust}, decoded from the 2 mm codes",
                 fontsize=12.5, x=0.02, ha="left", y=0.985)
    role = {"parent": "a parent of the image in stages 115–119, so the shift estimates the average effect of do(%s) "
                      "if nothing left unadjusted (scanner protocol, ADNI phase, birth cohort) moves with it" % NAME[x],
            "child": "a child of the image where oriented: the shift is the anatomy that goes with the change, "
                     "not do(%s) and not the features it depends on" % NAME[x],
            "not adjacent": "never adjacent to the image in stages 115–119 (independent given other nodes); with "
                            "only demographics fixed, this is an association map"}[v["role"]]
    fig.text(0.02, 0.945,
             "\n".join([f"{NAME[x]} is {role}; n = {v['n']}.",
                        "Decoded shift: mean over subjects of D(z + δ) − D(z), δ the code's slope on the variable "
                        "at fixed covariates. Image's map: each voxel's slope across the same subjects.",
                        "Both are differences between people, not counterfactuals: no one's scan at a different value "
                        "is observed.",
                        f"Top row: the decoded mean scan of all {score['counts']['main in the bank']:,} main "
                        "subjects, and the same with one average shift added to everyone's code.",
                        "r_x: median over 20 halvings of corr(decoded map from one half, image map from the other); "
                        "a noise-free map would reach about √ of the image's own cross-half agreement.",
                        "Right half: a decoded map's noise lives in the code's 20 directions, so its null SD is "
                        "smaller and its values run larger than the image's.",
                        "Red: brighter after the change. Black: outside the brain mask (non-zero in 90% of "
                        "training scans). Subject's left on the left; sagittal front to the right."]),
             fontsize=8.5, ha="left", va="top", color="0.25")
    path = out / f"{x}_{view}.png"
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def score_rows(score):
    rows = []
    for x in VARIABLES:
        for view in VIEWS:
            ceiling = score["ceiling"][x][view]["r"]
            for label, cells in score["cells"][x].items():
                c = cells[view]
                arm, seed = label.split("_s")[0], label.split("_s")[1].split("_")[0]
                rows.append({"variable": x, "view": view, "arm": arm, "seed": seed,
                             "decoder": "own" if label.endswith("_own") else "refit", "r_x": round(c["r"], 4),
                             "null_q95": round(c["null_q95"], 4), "above": c["above"],
                             "partial_r2": round(c["partial"]["r2"], 4),
                             "partial_null_q95": round(c["partial"]["null_q95"], 4),
                             "linearization": round(c["linearization"], 4), "same_sample_r": round(c["full_r"], 4),
                             "ceiling_c_x": round(ceiling, 4), "sqrt_c_x": round(float(np.sqrt(max(ceiling, 0))), 4),
                             "n": score["variables"][x]["n"]})
    return rows


def score_figure(score, out):
    rows = score_rows(score)
    with open(out / "scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.76, bottom=0.12, wspace=0.05)
    for ax, view in zip(axes, VIEWS):
        for i, x in enumerate(VARIABLES):
            ceiling = score["ceiling"][x][view]["r"]
            ax.plot([i - 0.38, i + 0.38], [ceiling] * 2, color="0.2", lw=1.5)
            ax.plot([i - 0.38, i + 0.38], [np.sqrt(max(ceiling, 0))] * 2, color="0.2", lw=1.2, ls=(0, (3, 2)))
            for k, arm in enumerate(ARMS):
                mine = [r for r in rows if r["variable"] == x and r["view"] == view and r["arm"] == arm
                        and r["decoder"] == "refit"]
                at = i + (-0.14 if arm == "C" else 0.14)
                q95 = max(r["null_q95"] for r in mine)
                ax.plot([at - 0.09, at + 0.09], [q95] * 2, color="0.55", lw=1.5)
                ax.scatter([at + d for d in (-0.05, 0, 0.05)], [r["r_x"] for r in mine], s=30, color=ARM_COLOUR[arm],
                           edgecolor="white", linewidth=0.8, zorder=3, label=f"{ARM_NAME[arm]} (3 seeds)" if i == 0 else None)
        ax.set_xticks(range(len(VARIABLES)), [f"{NAME[x]}\nn = {score['variables'][x]['n']}" for x in VARIABLES],
                      fontsize=8.5)
        ax.set_title(view.upper(), fontsize=10, loc="left")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("cross-half agreement r_x", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color="0.2", lw=1.5), plt.Line2D([], [], color="0.2", lw=1.2, ls=(0, (3, 2))),
                plt.Line2D([], [], color="0.55", lw=1.5)]
    labels += ["image's own cross-half agreement c_x", "√c_x (a noise-free map's bound)", "null's 95% point"]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.07, 0.885), ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Stage 176: how well each code's decoded shift matches the image's own map, across halves",
                 fontsize=11.5, x=0.02, ha="left", y=0.985)
    fig.text(0.02, 0.925, "Refit decoders; seeds 42, 1, 2. Rules G, V and D use r_x against its null; c_x and √c_x "
             "are described only.", fontsize=8.5, color="0.25", ha="left", va="top")
    path = out / "scores.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maps", type=Path, default=HERE / "out" / "maps.npz")
    parser.add_argument("--score", type=Path, default=HERE / "out" / "score.json")
    parser.add_argument("--out", type=Path, default=HERE / "out" / "figures")
    parser.add_argument("--axial", type=int, default=46)
    parser.add_argument("--coronal", type=int, default=40)
    parser.add_argument("--sagittal", type=int, default=62)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    maps = np.load(args.maps)
    score = json.loads(args.score.read_text())
    slices = {"axial": args.axial, "coronal": args.coronal, "sagittal": args.sagittal}
    print(score_figure(score, args.out))
    for x in VARIABLES:
        for view in VIEWS:
            print(map_figure(maps, score, x, view, slices, args.out))


if __name__ == "__main__":
    main()
