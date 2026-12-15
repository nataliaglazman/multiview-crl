"""Stage 212's 256 boxes (GEO256: k-means on the coordinates of the cluster's domain, seed 156; the job's own labels,
run/parcels212.npz) drawn on the public MNI152 template at 1 mm (templateflow's tpl-MNI152Lin, the grid the ADNI scans
were registered to). Rows: the boxes, with the ones the rule chose; each box's own-part read of MTL, then of DGM
(run/score.json); the anatomical crops MT and DG for reference. No ADNI scan is used: labels and reads are aggregates.

    python render212.py TEMPLATE_1MM_T1 OUT.png
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage200"), str(HERE.parent / "stage156"), str(HERE.parents[1])]
import render_parcels as RP  # noqa: E402

# (plane, axis, MNI mm, what the cut shows)
CUTS = (("axial", 2, -20, "hippocampus and amygdala"), ("axial", 2, 6, "deep grey"),
        ("coronal", 1, -16, "through the hippocampus"), ("coronal", 1, 2, "through the putamen"))
MTL, DGM = "#f47230", "#257de0"
CHOSEN = {214: ("MTL box", MTL), 121: ("DGM box", DGM), 28: ("DGM, plain best", DGM)}
KEY = ("orange: the box chosen for MTL in every fold (214, left hippocampus and amygdala)\n"
       "blue: the box chosen for DGM in every fold (121, right putamen)   pale blue: DGM's plain best box (028, left "
       "putamen)")
SCALE = {"MTL": 0.10, "DGM": 0.15}


def edges(p):
    """Both sides of every change of label (2-pixel lines), inside the domain."""
    e = np.zeros(p.shape, bool)
    for axis in (0, 1):
        a = np.moveaxis(p, axis, 0)
        m = np.moveaxis(e, axis, 0)
        d = a[:-1] != a[1:]
        m[:-1] |= d
        m[1:] |= d
    return e & (p >= 0)


def main(argv=None):
    import matplotlib
    import matplotlib.patheffects as pe
    import nibabel as nib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb

    argv = sys.argv[1:] if argv is None else argv
    image = nib.as_closest_canonical(nib.load(argv[0]))
    assert image.shape == RP.GRID and np.allclose(image.affine[:3, 3], RP.ORIGIN), (image.shape, image.affine)
    t1 = np.asarray(image.dataobj, np.float32)
    labels = RP.to_1mm(np.load(HERE / "run" / "parcels212.npz")["GEO256"])
    crops = {c: RP.to_1mm(m.astype(np.int16)) > 0 for c, m in np.load(HERE.parent / "stage156" / "crops_anat.npz").items()
             if c in ("MT", "DG")}
    reads = json.loads((HERE / "run" / "score.json").read_text())["sets"]["GEO256"]["reads"]
    value = {g: np.array([reads[f"GEO256_{i:03d}"]["unique"][g] for i in range(256)]) for g in SCALE}
    ramps = {"MTL": LinearSegmentedColormap.from_list("mtl", ["#3a1a08", MTL, "#ffd2b8"]),
             "DGM": LinearSegmentedColormap.from_list("dgm", ["#0a1f3a", DGM, "#cfe3fb"])}
    rows = ("The 256 boxes", "MTL own part, read per box", "DGM own part, read per box", "Anatomical masks MT, DG")
    fig, axes = plt.subplots(len(rows), len(CUTS), figsize=(3.3 * len(CUTS), 3.6 * len(rows)), facecolor="black")
    vmax = np.percentile(t1[t1 > 0], 99.5)
    for r, row in enumerate(rows):
        for c, (plane, axis, mm, what) in enumerate(CUTS):
            ax = axes[r, c]
            _, one = RP.bank_index(mm, axis)
            bg = RP.take(t1, axis, one)
            p = RP.take(labels, axis, one)
            ax.imshow(bg, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            rgba = np.zeros(p.shape + (4,))
            edge = edges(p)
            if r == 0:
                rgba[edge] = (1, 1, 1, 0.55)
                for i, (_, hue) in CHOSEN.items():
                    rgba[p == i] = (*to_rgb(hue), 0.75 if i != 28 else 0.4)
            elif r in (1, 2):
                g = ("MTL", "DGM")[r - 1]
                norm = Normalize(0, SCALE[g])
                lut = np.zeros((256, 4))
                ok = value[g] > 0.01
                lut[ok] = ramps[g](norm(value[g][ok]))
                lut[ok, 3] = 0.85
                inside = p >= 0
                rgba[inside] = lut[p[inside]]
                rgba[edge & ~(rgba[..., 3] > 0)] = (1, 1, 1, 0.18)
            else:
                for crop, hue in (("MT", MTL), ("DG", DGM)):
                    rgba[RP.take(crops[crop], axis, one)] = (*to_rgb(hue), 0.7)
                rgba[edge] = (1, 1, 1, 0.18)
            ax.imshow(rgba, interpolation="nearest")
            if r == 0:
                for i in CHOSEN:
                    ys, xs = np.nonzero(p == i)
                    if len(xs) > 40:
                        ax.text(xs.mean(), ys.mean(), f"{i:03d}", ha="center", va="center", color="white", fontsize=8,
                                fontweight="bold", path_effects=[pe.withStroke(linewidth=2.2, foreground="black")])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                coord = {0: "x", 1: "y", 2: "z"}[axis]
                ax.set_title(f"{plane}, {coord} = {mm} mm\n{what}", color="white", fontsize=10)
            if c == 0:
                ax.set_ylabel(row, color="white", fontsize=11)
            ax.text(0.02, 0.02, "L", color="white", fontsize=8, transform=ax.transAxes)
            ax.text(0.95, 0.02, "R", color="white", fontsize=8, transform=ax.transAxes)
    fig.subplots_adjust(top=0.915, right=0.9, hspace=0.12, wspace=0.04)
    for r, g in ((1, "MTL"), (2, "DGM")):
        box = axes[r, -1].get_position()
        cax = fig.add_axes([0.915, box.y0 + 0.1 * box.height, 0.012, 0.8 * box.height])
        bar = fig.colorbar(ScalarMappable(Normalize(0, SCALE[g]), ramps[g]), cax=cax)
        bar.ax.tick_params(colors="white", labelsize=8)
        bar.outline.set_edgecolor("white")
        bar.set_label("own-part R² (blank: under .01)", color="white", fontsize=8)
    fig.suptitle("Stage 212: the 256 boxes (k-means on coordinates, no labels) on the MNI152 template", color="white",
                 fontsize=12, y=0.99)
    fig.text(0.5, 0.962, KEY, ha="center", va="top", color="#bbbbbb", fontsize=8.5)
    fig.savefig(argv[1], dpi=110, facecolor="black", bbox_inches="tight")
    print("wrote", argv[1])


if __name__ == "__main__":
    main()
