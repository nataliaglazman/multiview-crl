"""What the per-box T1-FLAIR codes identify, box by box. Stage 221: stage 212's 256 boxes, the per-box InfoNCE codes
at 160,000 steps (32 units, seeds 42, 1, 2), read on the 431 held-out people (val and test splits) unless marked.
  box_identifiability.png       three columns, one dot per box:
    T1 and FLAIR share it   held-out correlation of the T1 and FLAIR codes' strongest shared direction (mean of the
                            three seeds), against the same with the people's pairing shuffled (95th percentile, grey);
    other seeds find it     kernel-ridge R² of one seed's shared block predicted from another's, held out, averaged
                            over the block's units and the six ordered seed pairs (rule R221 b);
    other boxes predict it  R² of the block from five components of the other 255 boxes (mean of the seeds).
  box_identifiability_map.png   the middle column per box on the MNI152 template.
Numbers: `causal/stage221/run/score.json`. Boxes: stage 212's GEO256 labels (`causal/stage212/run/parcels212.npz`)
placed on the 1 mm grid by stage 200's render_parcels. Template: templateflow's tpl-MNI152Lin at 1 mm and its brain
mask (copied here; public). Nothing is recomputed; the medians are checked against stage 221's published lines.
Stage 221's count of shared directions is not shown: it was withdrawn on 16 Dec (the rule gives it for 4 latents).
No untrained-code reference exists yet for the seed agreement.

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
from matplotlib.colors import Normalize  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(D / "causal/stage200"), str(D / "causal/stage156"), str(D)]
import render_parcels as RP  # noqa: E402

INK, MID, FAINT, GREY, BLUE = "#222222", "#6b6b6b", "#eeeeee", "#a6a6a6", "#2a78d6"
SEEDS = ("42", "1", "2")
# (plane, axis, MNI mm, what the cut shows): stage 212's render cuts
CUTS = (("axial", 2, -20, "Hippocampus and amygdala"), ("axial", 2, 6, "Deep grey"),
        ("coronal", 1, -16, "Through the hippocampus"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": MID,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})


def fmt(v):
    return f"{v:.2f}".replace("0.", ".", 1)


def load():
    s = json.loads((D / "causal/stage221/run/score.json").read_text())
    assert s["codes"]["length"] == "160k" and s["r221"]["boxes_compared"] == 256, (s["codes"], s["r221"])
    rows = []
    for b in range(256):
        per = [s["boxes"][k][str(b)] for k in SEEDS]
        assert all(p["box"] == b for p in per), b
        rows.append({"box": b, "t1_flair_r": float(np.mean([p["agreement"][0] for p in per])),
                     "shuffled_r95": float(np.mean([p["null95"][0] for p in per])),
                     "seed_agreement": s["seed_agreement"][str(b)],
                     "other_boxes": float(np.mean([s["global_share"][k][str(b)] for k in SEEDS]))})
    # stage 221's published lines: first direction .91 (median), seed agreement .754, global share .08 in every seed
    pooled_first = [s["boxes"][k][str(b)]["agreement"][0] for k in SEEDS for b in range(256)]
    assert fmt(statistics.median(pooled_first)) == ".91", statistics.median(pooled_first)
    assert abs(statistics.median(r["seed_agreement"] for r in rows) - s["r221"]["median_seed_r2"]) < 1e-12
    for k in SEEDS:
        assert fmt(statistics.median(s["global_share"][k].values())) == ".08", k
    return rows


def columns(rows, out):
    first = np.array([r["t1_flair_r"] for r in rows])
    null = np.array([r["shuffled_r95"] for r in rows])
    agree = np.array([r["seed_agreement"] for r in rows])
    other = np.array([r["other_boxes"] for r in rows])
    rng = np.random.default_rng(221)

    fig, ax = plt.subplots(figsize=(4.4, 3.5), dpi=300)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.82, bottom=0.30)
    cols = ((first, "T1 and FLAIR\nshare it\n(r)"), (agree, "Other seeds\nfind it\n(R²)"),
            (other, "Other boxes\npredict it\n(R²)"))
    for i, (v, _) in enumerate(cols):
        ax.scatter(i + rng.uniform(-0.17, 0.17, v.size), v, s=4, color=BLUE, alpha=0.5, linewidths=0, zorder=2)
        med = float(np.median(v))
        ax.plot([i - 0.24, i + 0.24], [med, med], color=INK, lw=1.4, zorder=3)
        ax.text(i + 0.27, med, fmt(med), ha="left", va="center", fontsize=8, color=INK)
    ax.scatter(rng.uniform(-0.17, 0.17, null.size), null, s=4, color=GREY, alpha=0.6, linewidths=0, zorder=2)
    ax.text(0.27, float(np.median(null)), f"shuffled\npairs {fmt(float(np.median(null)))}", ha="left", va="center",
            fontsize=6.8, color=MID)
    ax.set_xticks(range(3), [c[1] for c in cols])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 2.75)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.grid(axis="y", color=FAINT, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.03, 0.965, "Each box code is shared, reproducible and local", fontsize=9.5, color=INK, weight="bold",
             va="top")
    fig.text(0.03, 0.905, "ADNI, 256 boxes, one dot per box; bar: median", fontsize=7.5, color=MID, va="top")
    fig.text(0.03, 0.03, "Per-box T1–FLAIR contrastive codes, 32 units, 160,000 steps, three seeds (stage 221).\n"
             "Held out: 431 people no seed trained on. No reference from untrained codes yet\nfor the middle column.",
             fontsize=6.3, color=MID, va="bottom")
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
    value = np.array([r["seed_agreement"] for r in rows])
    norm, cmap = Normalize(0.6, 0.9), plt.get_cmap("viridis")
    vmax = np.percentile(t1[t1 > 0], 99.5)

    fig, axes = plt.subplots(1, len(CUTS), figsize=(6.6, 3.1), dpi=300)
    fig.subplots_adjust(left=0.02, right=0.88, top=0.74, bottom=0.08, wspace=0.04)
    for ax, (plane, axis, mm, what) in zip(axes, CUTS):
        _, one = RP.bank_index(mm, axis)
        bg = RP.take(t1, axis, one)
        h = RP.take(head, axis, one)
        p = RP.take(labels, axis, one)
        ax.imshow(np.where(h, bg, np.nan), cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        rgba = cmap(norm(value[np.clip(p, 0, None)]))
        rgba[..., 3] = np.where(p >= 0, 0.88, 0.0)
        rgba[RP.boundaries(p)] = (1, 1, 1, 0.55)
        ax.imshow(rgba, interpolation="nearest")
        rr, cc = np.where(h)
        ax.set_xlim(cc.min() - 3, cc.max() + 3)
        ax.set_ylim(rr.max() + 3, rr.min() - 3)
        ax.set_title(f"{what}\n{plane}, {mm:+d} mm", fontsize=7.3, color=INK)
        ax.text(0.02, 0.02, "L", transform=ax.transAxes, fontsize=7, color=MID)
        ax.text(0.98, 0.02, "R", transform=ax.transAxes, fontsize=7, color=MID, ha="right")
        ax.axis("off")
    cax = fig.add_axes([0.905, 0.17, 0.018, 0.5])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    bar.set_ticks([0.6, 0.7, 0.8, 0.9], labels=[".6", ".7", ".8", ".9"])
    bar.set_label("Seed agreement (R²)", fontsize=7.3)
    bar.outline.set_linewidth(0.4)
    med = statistics.median(value)
    fig.text(0.02, 0.965, "Other seeds find the same content in every box", fontsize=9.5, color=INK, weight="bold",
             va="top")
    fig.text(0.02, 0.89, f"Median R² {fmt(med)}, range {fmt(value.min())}–{fmt(value.max())} over 256 boxes; "
             "431 people no seed trained on (stage 221)", fontsize=7.3, color=MID, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"box_identifiability_map.{ext}", facecolor="white")
    plt.close(fig)
    centres = {b: np.argwhere(labels == b).mean(0) + RP.ORIGIN for b in range(256)}
    return centres


def main(out):
    rows = load()
    out.mkdir(parents=True, exist_ok=True)
    columns(rows, out)
    centres = brain_map(rows, out)
    for r in rows:
        r["centre_mni_x"], r["centre_mni_y"], r["centre_mni_z"] = (round(float(v), 1) for v in centres[r["box"]])
    for key in ("t1_flair_r", "shuffled_r95", "seed_agreement", "other_boxes"):
        v = [r[key] for r in rows]
        print(f"{key}: median {statistics.median(v):.3f}, range {min(v):.3f}–{max(v):.3f}")
    with open(out / "box_identifiability.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
