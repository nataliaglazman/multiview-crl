"""What the per-box T1-FLAIR codes identify, box by box, beside the same networks before training. Trained: stage
221's codes (stage 212's 256 boxes, per-box InfoNCE at 160,000 steps, 32 units, seeds 42, 1, 2). Untrained: the same
three networks at step 0 (stage 213's exports). Both read by stage 264 on the 431 held-out people (val and test splits).
  box_identifiability.png       three columns, one dot per box, trained (blue) beside untrained (orange):
    T1 and FLAIR share it   held-out correlation of the T1 and FLAIR codes' strongest shared direction (mean of the
                            three seeds); dashed: the same with the people's pairing shuffled (95th percentile, median);
    other seeds find it     R² of each seed's first k shared directions predicted from another seed's shared part
                            (reader W, mean over the seeds), k the fewest shared directions among the box's six codes
                            (stage 264's matched width, rule R264); 228 boxes, since in 28 an untrained code shares
                            nothing;
    other boxes predict it  R² of the shared part from five components of the other 255 boxes (mean of the seeds).
  box_identifiability_map.png   what training adds to the middle column, per box, on the MNI152 template.
Numbers: stage 264's per-box values (`causal/stage264/run/score.json`). The trained values are stage 264's rebuild
without charts, as for the untrained codes: they equal stage 221's except in the 20 boxes stage 221 charted. (This
figure's first version, 18 Dec 13:13, showed stage 221's values and its whole-part seed agreement, with no untrained
reference.) Boxes: stage 212's GEO256 labels placed on the 1 mm grid by stage 200's render_parcels. Template:
templateflow's tpl-MNI152Lin at 1 mm and its brain mask (copied here; public). Nothing is recomputed; the medians are
checked against stage 264's report.

    python box_identifiability.py [OUT_DIR]     (needs nibabel; writes both figures as .png and .pdf, and the .csv twin)
"""

import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(D / "causal/stage200"), str(D / "causal/stage156"), str(D)]
import render_parcels as RP  # noqa: E402

INK, MID, FAINT, GREY = "#222222", "#6b6b6b", "#eeeeee", "#a6a6a6"
BLUE, ORANGE = "#257de0", "#f47230"  # the dataviz reference palette's categorical slots 1 and 2 (validated pair)
RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")  # its blue ramp, 100 to 700
KINDS = (("trained", "trained", BLUE), ("untrained", "twin", ORANGE))
# (plane, axis, MNI mm, what the cut shows): stage 212's render cuts
CUTS = (("axial", 2, -20, "Hippocampus and amygdala"), ("axial", 2, 6, "Deep grey"),
        ("coronal", 1, -16, "Through the hippocampus"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": MID,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "hatch.color": MID,
                     "hatch.linewidth": 0.5})


def fmt(v, sign=False):
    s = f"{v:+.2f}" if sign else f"{v:.2f}"
    return s.replace("0.", ".", 1)


def load():
    rep = json.loads((D / "causal/stage264/run/score.json").read_text())
    rule = rep["rule R264"]
    assert rep["stage"] == 264 and rule["words alone"] == "training raises seed agreement", rule["words"]
    assert rule["boxes in the rule"] == 228 and rep["g1"]["people"]["read"] == 431, rule
    rows = []
    for b in range(256):
        x = rep["boxes"][str(b)]
        a = x["A (W, mean over seeds)"]
        row = {"box": b, "k": x["k"]}
        for name, key, _ in KINDS:
            row[f"first_r_{name}"] = x["first r"][key]
            row[f"seeds_{name}"] = a.get(f"{key}|matched")
            row[f"other_{name}"] = x["other boxes"][key]
            row[f"seeds_whole_{name}"] = a.get(f"{key}|whole")
        row["gain"] = x["d matched"]
        rows.append(row)
    described = rep["described"]
    checks = (("seeds", described["matched A, median over the rule's boxes of the mean over seeds"], 0),
              ("first_r", described["first direction's held-out cross-scan r, mean over seeds per box"], "median"),
              ("other", described["other-box share (5 components of the other boxes' whole shared parts), mean over "
                                  "seeds per box"], "median"))
    for key, got, at in checks:
        for name, kind, _ in KINDS:
            v = [r[f"{key}_{name}"] for r in rows if r[f"{key}_{name}"] is not None]
            assert abs(statistics.median(v) - got[kind][at]) < 2e-4, (key, name, statistics.median(v), got[kind])
    assert sum(r["gain"] is None for r in rows) == 28 and all(r["k"] == 0 for r in rows if r["gain"] is None)
    shuffled = float(np.mean([described["its shuffled-pairing 95th percentile, mean over seeds per box"][k]["median"]
                              for _, k, _ in KINDS]))
    return rows, shuffled


def columns(rows, shuffled, out):
    rng = np.random.default_rng(264)
    fig, ax = plt.subplots(figsize=(5.2, 3.9), dpi=300)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.76, bottom=0.27)
    cols = (("first_r", "T1 and FLAIR\nshare it\n(r)"), ("seeds", "Other seeds\nfind it\n(R²)"),
            ("other", "Other boxes\npredict it\n(R²)"))
    off, jit, half = 0.2, 0.1, 0.13
    for i, (key, _) in enumerate(cols):
        for side, (name, _, color) in zip((-1, 1), KINDS):
            v = np.array([r[f"{key}_{name}"] for r in rows if r[f"{key}_{name}"] is not None])
            x = i + side * off
            ax.scatter(x + rng.uniform(-jit, jit, v.size), v, s=4, color=color, alpha=0.55, linewidths=0, zorder=2)
            med = float(np.median(v))
            ax.plot([x - half, x + half], [med, med], color=INK, lw=1.3, zorder=3)
            ax.text(x + side * (half + 0.03), med, fmt(med), ha="right" if side < 0 else "left", va="center",
                    fontsize=7.5, color=INK)
    ax.plot([-0.36, 0.36], [shuffled, shuffled], color=GREY, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.text(0.39, shuffled, f"shuffled\npairs {fmt(shuffled)}", ha="left", va="center", fontsize=6.8, color=MID)
    ax.set_xticks(range(3), [c[1] for c in cols])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.62, 2.62)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.grid(axis="y", color=FAINT, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", ms=4.5, color=BLUE, label="trained (160,000 steps)"),
               Line2D([], [], marker="o", ls="", ms=4.5, color=ORANGE, label="the same networks before training")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.875), ncol=2, frameon=False, fontsize=7.5,
               handletextpad=0.2, columnspacing=1.4, labelcolor=INK)
    fig.text(0.03, 0.97, "Training makes box codes more shared, reproducible and local", fontsize=9.5, color=INK,
             weight="bold", va="top")
    fig.text(0.03, 0.915, "ADNI, 256 boxes, one dot per box; bar: median", fontsize=7.5, color=MID, va="top")
    fig.text(0.03, 0.025, "Per-box T1–FLAIR contrastive codes (32 units, three seeds; stage 221) and the same networks "
             "before\ntraining (stage 264), on 431 people no seed trained on. Other seeds: each seed's strongest shared\n"
             "directions predicted from another seed's, at matched width; 228 boxes (in 28, an untrained code\n"
             "shares nothing between the scans).", fontsize=6.3, color=MID, va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"box_identifiability.{ext}", facecolor="white")
    plt.close(fig)


def brain_map(rows, out):
    img = nib.as_closest_canonical(nib.load(HERE / "tpl-MNI152Lin_res-01_T1w.nii.gz"))
    assert img.shape == RP.GRID and np.allclose(img.affine[:3, 3], RP.ORIGIN), (img.shape, img.affine)
    t1 = np.asarray(img.dataobj, np.float32)
    labels = RP.to_1mm(np.load(D / "causal/stage212/run/parcels212.npz")["GEO256"])
    mask = nib.as_closest_canonical(nib.load(HERE / "tpl-MNI152Lin_res-01_desc-brain_mask.nii.gz"))
    assert mask.shape == RP.GRID and np.allclose(mask.affine, img.affine)
    head = (np.asarray(mask.dataobj) > 0.5) | (labels >= 0)  # the brain and every box; white outside
    assert set(np.unique(labels[labels >= 0])) == set(range(256))
    gain = np.array([np.nan if r["gain"] is None else r["gain"] for r in rows])
    none = np.isnan(gain)
    norm, cmap = Normalize(0, 0.7), LinearSegmentedColormap.from_list("blue_ramp", RAMP)
    vmax = np.percentile(t1[t1 > 0], 99.5)

    fig, axes = plt.subplots(1, len(CUTS), figsize=(6.6, 3.5), dpi=300)
    fig.subplots_adjust(left=0.02, right=0.87, top=0.67, bottom=0.07, wspace=0.04)
    for ax, (plane, axis, mm, what) in zip(axes, CUTS):
        _, one = RP.bank_index(mm, axis)
        bg = RP.take(t1, axis, one)
        h = RP.take(head, axis, one)
        p = RP.take(labels, axis, one)
        ax.imshow(np.where(h, bg, np.nan), cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        safe = np.clip(p, 0, None)
        rgba = cmap(norm(np.nan_to_num(gain[safe])))
        rgba[..., 3] = np.where(p >= 0, 0.9, 0.0)
        left_out = (p >= 0) & none[safe]
        rgba[left_out] = (1, 1, 1, 0.8)
        rgba[RP.boundaries(p)] = (1, 1, 1, 0.55)
        ax.imshow(rgba, interpolation="nearest")
        if left_out.any():
            ax.contourf(np.arange(p.shape[1]), np.arange(p.shape[0]), left_out.astype(float), levels=[0.5, 1.5],
                        colors="none", hatches=["////"])
        rr, cc = np.where(h)
        ax.set_xlim(cc.min() - 3, cc.max() + 3)
        ax.set_ylim(rr.max() + 3, rr.min() - 3)
        ax.set_title(f"{what}\n{plane}, {mm:+d} mm", fontsize=7.3, color=INK)
        ax.text(0.02, 0.02, "L", transform=ax.transAxes, fontsize=7, color=MID)
        ax.text(0.98, 0.02, "R", transform=ax.transAxes, fontsize=7, color=MID, ha="right")
        ax.axis("off")
    cax = fig.add_axes([0.89, 0.17, 0.018, 0.43])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    bar.set_ticks([0, 0.2, 0.4, 0.6], labels=["0", "+.2", "+.4", "+.6"])
    bar.set_label("Added by training (R²)", fontsize=7.3)
    bar.outline.set_linewidth(0.4)
    fig.legend(handles=[Patch(facecolor="white", edgecolor=MID, hatch="////", lw=0.5,
                              label=f"an untrained code shares nothing here ({int(none.sum())} boxes)")],
               loc="upper left", bbox_to_anchor=(0.015, 0.835), frameon=False, fontsize=7, labelcolor=INK,
               handlelength=1.4, handleheight=1.0)
    g = gain[~none]
    fig.text(0.02, 0.965, f"Training raises seed agreement in all {g.size} comparable boxes", fontsize=9.5, color=INK, weight="bold",
             va="top")
    fig.text(0.02, 0.91, f"Trained minus untrained seed agreement at matched width: median {fmt(np.median(g), True)}, "
             f"range {fmt(g.min(), True)} to {fmt(g.max(), True)} over {g.size} boxes;\n431 people no seed trained on "
             "(stage 264)",
             fontsize=7.3, color=MID, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"box_identifiability_map.{ext}", facecolor="white")
    plt.close(fig)
    return {b: np.argwhere(labels == b).mean(0) + RP.ORIGIN for b in range(256)}


def main(out):
    rows, shuffled = load()
    out.mkdir(parents=True, exist_ok=True)
    columns(rows, shuffled, out)
    centres = brain_map(rows, out)
    for r in rows:
        r["centre_mni_x"], r["centre_mni_y"], r["centre_mni_z"] = (round(float(v), 1) for v in centres[r["box"]])
    for key in [k for k in rows[0] if k not in ("box", "k") and not k.startswith("centre")]:
        v = [r[key] for r in rows if r[key] is not None]
        print(f"{key}: {len(v)} boxes, median {statistics.median(v):.3f}, range {min(v):.3f}–{max(v):.3f}")
    print(f"shuffled pairs (mean of the two kinds' medians): {shuffled:.4f}")
    with open(out / "box_identifiability.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
