"""Stage 156: an approximate picture of the GEO8 and GEO16 parcels. The job cuts them (region_adni.geometric, k-means
on voxel coordinates, seed 156) from a domain built on the cluster from the training images (sd > 2% of its maximum);
that domain is not on the PC, so here the domain is the population brain (labelled in at least half of the 2,592
segmentations, render/population.npz). The parcels' layout is close to the job's but not identical.

    python render_geo.py
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import region_adni as RA  # noqa: E402

PLANES = (("axial", 2, 40), ("axial", 2, 30), ("coronal", 1, 45), ("coronal", 1, 58), ("sagittal", 0, 32),
          ("sagittal", 0, 48))


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    background = np.load(HERE / "render" / "population.npz")["labelled"].astype(np.float32)
    domain = background >= 0.5
    rows = [(name, RA.geometric(domain, k)) for name, k in RA.GEO.items()]
    fig, axes = plt.subplots(len(rows), len(PLANES), figsize=(3.0 * len(PLANES), 3.2 * len(rows)))
    for r, (name, parcels) in enumerate(rows):
        k = RA.GEO[name]
        cmap = plt.get_cmap("tab10" if k <= 9 else "tab20")
        colours = [cmap(i)[:3] for i in range(cmap.N) if i not in ((7,) if k <= 9 else (14, 15))]  # no grey
        for ax, (plane, axis, index) in zip(axes[r], PLANES):
            def sl(a):
                return np.rot90(np.take(a, index, axis=axis))
            ax.imshow(sl(background), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            p = sl(parcels)
            rgba = np.zeros(p.shape + (4,))
            for i in range(k):
                rgba[p == i] = (*colours[i], 0.65)
            ax.imshow(rgba, interpolation="nearest")
            ax.set_title(f"{name} {plane} {index}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        sizes = np.bincount(parcels[parcels >= 0])
        print(f"{name}: {k} parcels, voxels per parcel {sizes.min()}-{sizes.max()} (domain {int(domain.sum())})")
    fig.suptitle("Stage 156: GEO8 (top) and GEO16 (bottom) parcels, k-means on voxel coordinates (seed 156). "
                 "Approximate: cut from the population brain, not the cluster's training-image domain", fontsize=10)
    fig.savefig(HERE / "render" / "geo_parcels_approx.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
