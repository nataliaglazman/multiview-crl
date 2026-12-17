"""What a box looks like at 1 mm and at 2 mm: stage 243's three anchor boxes (GEO256_214 medial temporal, _028 and _121
deep grey) on the public MNI152 template (templateflow's tpl-MNI152Lin, the 181 x 217 x 181 1 mm grid the ADNI scans
were registered to). The 2 mm image is the bank's own recipe (mean of each 2^3 block, centre 96^3 box), so it sits on
the grid stage 212's boxes were cut on. No ADNI scan is used: the template is an average of 152 brains, so it is
smoother than one person's scan.

Columns: the whole slice at 1 mm with the box outlined; the box at 1 mm; the same box at 2 mm; 1 mm minus 2 mm (the
detail only the 1 mm image has). The number on the last panel is that detail's share of the box's voxel-to-voxel
variance in this template (not across people, which is what the readout uses).

    /usr/bin/python3 res_1mm_vs_2mm.py                       # MNI152 (ICBM152 linear; ~/projects/mri_preproc/mni)
    /usr/bin/python3 res_1mm_vs_2mm.py colin27 COLIN27_T1    # templateflow's tpl-MNIColin27_T1w.nii.gz: one brain
                                                             # (27 scans of one person averaged), same 1 mm grid
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(D / "causal" / "stage200")]
import render_parcels as RP  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "mni152"
TEMPLATE = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "projects/mri_preproc/mni/icbm_avg_152_t1_tal_lin.nii"
WHAT = {"mni152": "the public MNI152 template (an average of 152 brains)",
        "colin27": "the public Colin27 brain (one person, 27 scans averaged)"}[TAG]
SUFFIX = "" if TAG == "mni152" else f"_{TAG}"
BOXES = (("GEO256_214", 214, "medial temporal box", 1), ("GEO256_028", 28, "deep grey box", 1),
         ("GEO256_121", 121, "deep grey box", 1))  # (name, label, what, axis of the cut: 1 = coronal)
PAD = 10  # 1 mm voxels of context around the box in the zoomed panels


def load(path):
    import nibabel as nib

    image = nib.as_closest_canonical(nib.load(path))
    assert image.shape == RP.GRID and np.allclose(image.affine[:3, 3], RP.ORIGIN), (image.shape, image.affine)
    return np.asarray(image.dataobj, np.float32)


def outline(m):
    edge = np.zeros(m.shape, bool)
    edge[:-1] |= m[:-1] != m[1:]
    edge[1:] |= m[1:] != m[:-1]
    edge[:, :-1] |= m[:, :-1] != m[:, 1:]
    edge[:, 1:] |= m[:, 1:] != m[:, :-1]
    return edge & m


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = np.load(D / "causal" / "stage212" / "run" / "parcels212.npz")
    brain = RP.to_1mm(labels["domain"].astype(np.int16)) > 0  # stage 212's box domain at 1 mm
    labels = labels["GEO256"]
    t1 = load(TEMPLATE) * brain
    # 2 mm as the bank makes it (block mean over brain voxels, centre box), then each 2 mm voxel back on its 2^3 block
    t2, _ = RP.B.block_mean(t1, brain, RP.K)
    t2 = RP.B.centre_box(t2, RP.RES)
    idx = []  # for each 1 mm index on each axis, its 2 mm bank index (as stage 200's to_1mm maps the boxes)
    for axis in range(3):
        one = np.arange(RP.GRID[axis])
        b = np.array([RP.bank_index(v + RP.ORIGIN[axis], axis)[0] for v in one])
        ok = (one < RP.GRID[axis] // RP.K * RP.K) & (b >= 0) & (b < RP.RES)
        idx.append((np.where(ok)[0], b[ok]))
    (xi, xb), (yi, yb), (zi, zb) = idx
    t2_on_1 = np.zeros(RP.GRID, np.float32)
    t2_on_1[np.ix_(xi, yi, zi)] = t2[np.ix_(xb, yb, zb)]
    t2_on_1 *= brain

    labels1 = RP.to_1mm(labels)
    vmax = float(np.percentile(t1[brain], 99.5))
    fig, axes = plt.subplots(len(BOXES), 4, figsize=(14, 3.7 * len(BOXES)), facecolor="white")
    rows = []
    for r, (name, lab, what, axis) in enumerate(BOXES):
        box = labels1 == lab
        n2, n1 = int((labels == lab).sum()), int(box.sum())
        centre = np.round(np.argwhere(box).mean(0)).astype(int)
        cut = centre[axis]
        mm = cut + RP.ORIGIN[axis]
        inside = box & brain
        fine = (t1 - t2_on_1)[inside]
        share = float(fine.var() / t1[inside].var())
        rows.append({"box": name, "voxels_2mm": n2, "voxels_1mm": n1, "fine_detail_share_of_variance": round(share, 3),
                     "cut": f"{'xyz'[axis]} = {mm:.0f} mm"})
        sl = lambda a: RP.take(a, axis, cut)  # noqa: E731
        m = sl(box)
        ys, xs = np.where(m)
        y0, y1 = max(ys.min() - PAD, 0), ys.max() + PAD + 1
        x0, x1 = max(xs.min() - PAD, 0), xs.max() + PAD + 1
        panels = ((sl(t1), "1 mm, whole slice"), (sl(t1)[y0:y1, x0:x1], f"1 mm ({n1:,} voxels in the box)"),
                  (sl(t2_on_1)[y0:y1, x0:x1], f"2 mm ({n2:,} voxels in the box)"),
                  (sl(t1 - t2_on_1)[y0:y1, x0:x1], f"1 mm minus 2 mm\n(detail only 1 mm has: {share:.0%} of the "
                                                   "box's variance here)"))
        for c, (img, title) in enumerate(panels):
            ax = axes[r, c]
            if c == 3:
                lim = vmax * 0.35
                ax.imshow(img, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
            else:
                ax.imshow(img, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            mm_ = m if c == 0 else m[y0:y1, x0:x1]
            edge = outline(mm_)
            rgba = np.zeros(edge.shape + (4,))
            rgba[edge] = (1.0, 0.65, 0.0, 1.0) if c != 3 else (0.0, 0.0, 0.0, 0.8)
            ax.imshow(rgba, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{name}\n{what}\ncoronal y = {mm:.0f} mm", fontsize=10)
    fig.suptitle(f"Stage 243's anchor boxes at 1 mm and at 2 mm, on {WHAT}; no ADNI scan. "
                 "Orange: the box.", fontsize=11)
    fig.tight_layout()
    HERE.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"res_1mm_vs_2mm{SUFFIX}.{ext}", dpi=130, bbox_inches="tight")
    with open(HERE / f"res_1mm_vs_2mm{SUFFIX}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
