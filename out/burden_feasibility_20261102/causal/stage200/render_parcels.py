"""Stage 200's grid parcels (GEO8, GEO16, GEO64: k-means on voxel coordinates, seed 156) drawn on the public MNI152
template (templateflow's tpl-MNI152Lin, the 181 x 217 x 181 1 mm grid the ADNI scans were registered to), at 1 mm and
at 2 mm (the template through the bank's own block mean and centre box, so it sits on the 96^3 bank grid). No ADNI
scan is used.

Approximate: the job cut the parcels from a domain built on the cluster from the training images (sd > 2% of its
maximum; 290,818 voxels). That domain is not on the PC, so here it is the voxels any of stage 156's 2,592 segmentations
labels (render/population.npz > 0; 286,482 voxels). Parcel sizes are printed beside the job's for comparison, and parcel
numbers here need not match the job's.

    python render_parcels.py TEMPLATE_1MM_T1 [--exact PARCELS_NPZ]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "stage156"), str(D)]
import adni_bank as B  # noqa: E402
import region_adni as R  # noqa: E402

GRID, K, RES = (181, 217, 181), 2, 96
ORIGIN = np.array([-90.0, -126.0, -72.0])
GRIDS = {"GEO8": 8, "GEO16": 16, "GEO64": 64}
JOB_SIZES = {"GEO8": (34119, 38927), "GEO16": (16348, 19844), "GEO64": (3982, 5144)}  # stage 200's rules.txt
# (plane, axis, MNI mm, what the cut shows)
CUTS = (("axial", 2, -14, "hippocampus level"), ("axial", 2, 4, "deep grey level"),
        ("coronal", 1, -20, "through hippocampus and thalamus"), ("sagittal", 0, -26, "left hemisphere"))
PALETTE = ("#e6a23c", "#3b82c4", "#4caf7a", "#c2549d", "#8a6fd1", "#d9534f", "#2bb3b1", "#9c8f2c")


def bank_index(mm, axis):
    """MNI mm on one axis -> the 2 mm bank's index (block of 2 from the 1 mm grid, then the centre 96 box)."""
    one = int(round(mm - ORIGIN[axis]))
    shift = (RES - GRID[axis] // K * K // K) // 2 if GRID[axis] // K < RES else -((GRID[axis] // K - RES) // 2)
    return one // K + shift, one


def to_1mm(labels):
    """2 mm bank labels -> the 1 mm grid (each bank voxel covers a 2^3 block), -1 outside."""
    out = np.full(GRID, -1, np.int16)
    idx = []
    for axis in range(3):
        one = np.arange(GRID[axis])
        b = np.array([bank_index(v + ORIGIN[axis], axis)[0] for v in one])
        ok = (one < GRID[axis] // K * K) & (b >= 0) & (b < RES)
        idx.append((np.where(ok)[0], b[ok]))
    (xi, xb), (yi, yb), (zi, zb) = idx
    out[np.ix_(xi, yi, zi)] = labels[np.ix_(xb, yb, zb)]
    return out


def colouring(labels, k):
    """Greedy colours so that touching parcels differ (face neighbours on the grid)."""
    touch = [set() for _ in range(k)]
    for axis in range(3):
        a = np.moveaxis(labels, axis, 0)
        p, q = a[:-1].ravel(), a[1:].ravel()
        m = (p >= 0) & (q >= 0) & (p != q)
        for i, j in set(zip(p[m].tolist(), q[m].tolist())):
            touch[i].add(j)
            touch[j].add(i)
    colour = {}
    for i in sorted(range(k), key=lambda i: -len(touch[i])):
        used = {colour[j] for j in touch[i] if j in colour}
        colour[i] = next(c for c in range(len(PALETTE)) if c not in used)
    return colour


def take(a, axis, index):
    return np.rot90(np.take(a, index, axis=axis))


def boundaries(p):
    edge = np.zeros(p.shape, bool)
    edge[:-1] |= p[:-1] != p[1:]
    edge[:, :-1] |= p[:, :-1] != p[:, 1:]
    return edge & (p >= 0)


def figure(background, rows, crops, res, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    fig, axes = plt.subplots(len(rows) + 1, len(CUTS), figsize=(3.4 * len(CUTS), 3.5 * (len(rows) + 1)),
                             facecolor="black")
    vmax = np.percentile(background[background > 0], 99.5)
    for r, (name, labels, colour) in enumerate(rows + [("ANAT MT, DG", None, None)]):
        for c, (plane, axis, mm, what) in enumerate(CUTS):
            ax = axes[r, c]
            bank, one = bank_index(mm, axis)
            index = one if res == 1 else bank
            ax.imshow(take(background, axis, index), cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            if labels is not None:
                p = take(labels, axis, index)
                rgba = np.zeros(p.shape + (4,))
                for i, ci in colour.items():
                    rgba[p == i] = (*to_rgb(PALETTE[ci]), 0.42)
                rgba[boundaries(p)] = (1, 1, 1, 0.9)
            else:
                rgba = np.zeros(take(background, axis, index).shape + (4,))
                for crop, hue in (("MT", "#e6a23c"), ("DG", "#3b82c4")):
                    m = take(crops[crop], axis, index)
                    rgba[m] = (*to_rgb(hue), 0.6)
            ax.imshow(rgba, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                coord = {0: "x", 1: "y", 2: "z"}[axis]
                ax.set_title(f"{plane} {coord} = {mm} mm\n{what}", color="white", fontsize=10)
            if c == 0:
                ax.set_ylabel(name, color="white", fontsize=12)
            if plane != "sagittal":
                ax.text(0.02, 0.02, "L", color="white", fontsize=8, transform=ax.transAxes)
                ax.text(0.95, 0.02, "R", color="white", fontsize=8, transform=ax.transAxes)
    fig.suptitle(f"Stage 200's grid parcels on the MNI152 template at {res} mm (approximate domain; parcels are "
                 f"2 mm boxes). Bottom row: the anatomical crops MT (orange) and DG (blue)", color="white",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110, facecolor="black", bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    import nibabel as nib

    ap = argparse.ArgumentParser()
    ap.add_argument("template")
    ap.add_argument("--exact", help="the cluster's adni/stage156/work/parcels.npz, if fetched (domain, GEO8, GEO16)")
    a = ap.parse_args(argv)
    image = nib.as_closest_canonical(nib.load(a.template))
    assert image.shape == GRID and np.allclose(image.affine[:3, 3], ORIGIN), (image.shape, image.affine)
    t1 = np.asarray(image.dataobj, np.float32)
    t2, _ = B.block_mean(t1, np.ones(GRID, bool), K)
    t2 = B.centre_box(t2, RES)
    if a.exact:
        domain = np.load(a.exact)["domain"]
        tag = "exact"
    else:
        domain = np.load(HERE.parent / "stage156" / "render" / "population.npz")["labelled"].astype(np.float32) > 0
        tag = "approx"
    print(f"domain: {int(domain.sum())} voxels ({tag}; the job's: 290818)")
    rows1, rows2 = [], []
    for name, k in GRIDS.items():
        labels = R.geometric(domain, k)
        if a.exact and name in ("GEO8", "GEO16"):
            assert (labels == np.load(a.exact)[name]).all(), f"{name} does not reproduce"
        sizes = np.bincount(labels[labels >= 0])
        print(f"{name}: voxels per parcel {sizes.min()}-{sizes.max()} (the job's: {JOB_SIZES[name][0]}-"
              f"{JOB_SIZES[name][1]})")
        colour = colouring(labels, k)
        rows2.append((name, labels, colour))
        rows1.append((name, to_1mm(labels), colour))
    crops = dict(np.load(HERE.parent / "stage156" / "crops_anat.npz"))
    out = HERE / "render"
    out.mkdir(exist_ok=True)
    figure(t2, rows2, crops, 2, out / f"parcels_2mm_{tag}.png")
    figure(t1, rows1, {c: to_1mm(m.astype(np.int16)) > 0 for c, m in crops.items()}, 1, out / f"parcels_1mm_{tag}.png")
    print("wrote", out / f"parcels_2mm_{tag}.png", "and", out / f"parcels_1mm_{tag}.png")


if __name__ == "__main__":
    main()
