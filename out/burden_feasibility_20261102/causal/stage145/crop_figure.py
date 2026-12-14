"""Stage 145's four crops (revision-1 masks, crop_masks.npz) drawn over one test subject's T1 and FLAIR, on the slices
that cut the most crops. Figure only; nothing is scored. Writes render_crops/crop_overlay.png."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage137"))
sys.path.insert(0, str(HERE))
import crop_gate as G  # noqa: E402
import factor_map as F  # noqa: E402

COLORS = {"V": "#378ADD", "L": "#E24B4A", "T": "#1D9E75", "C": "#BA7517"}
SHOWS = {"V": "brain, ventricle", "L": "brain, ventricle, burden", "T": "brain, thickness, temporal, lr, sulcal",
         "C": "brain, thickness, lr, sulcal"}
PLANES = (("axial", 2), ("coronal", 1), ("sagittal", 0))


def best_slice(masks, axis):
    """The slice cutting the most crops, ties broken by the smallest crop's voxel count in it."""
    other = tuple(a for a in range(3) if a != axis)
    counts = np.stack([m.sum(axis=other) for m in masks.values()])  # crops x slices
    present = (counts > 0).sum(0)
    return int(np.lexsort((counts.min(0), present))[-1])


def plane(volume, axis, index):
    return np.rot90(np.take(volume, index, axis=axis))


def main():
    masks = {c: np.load(HERE / "crop_masks.npz")[c].astype(bool) for c in F.CROPS}
    burden = F.factors("test")[:, 2]
    subject = int(np.argsort(burden)[int(0.9 * len(burden))])
    images = {v: np.asarray(np.load(G.BANK / f"test_{G.VIEWS[v]}.npy", mmap_mode="r")[subject], np.float32)
              for v in F.VIEWS}
    slices = {name: best_slice(masks, axis) for name, axis in PLANES}
    fig, axes = plt.subplots(2, 3, figsize=(12, 9.4))
    for row, view in enumerate(F.VIEWS):
        img = images[view]
        head = img != 0  # the bank's background is exactly 0; each subject's gain and bias shift the tissue
        lo, hi = np.percentile(img[head], [1, 99])
        cmap = matplotlib.colormaps["gray"].copy()
        cmap.set_bad("black")
        for col, (name, axis) in enumerate(PLANES):
            ax = axes[row, col]
            shown = np.ma.masked_where(~plane(head, axis, slices[name]), plane(img, axis, slices[name]))
            ax.imshow(shown, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            for c in F.CROPS:
                m = plane(masks[c], axis, slices[name])
                if m.any():
                    overlay = np.zeros(m.shape + (4,))
                    overlay[m] = matplotlib.colors.to_rgba(COLORS[c], 0.28)
                    ax.imshow(overlay, interpolation="nearest")
                    ax.contour(m.astype(float), levels=[0.5], colors=[COLORS[c]], linewidths=1.6)
            if row == 0:
                ax.set_title(f"{name} (slice {slices[name]})", fontsize=11)
            if col == 0:
                ax.set_ylabel(view, fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
    handles = [Patch(facecolor=matplotlib.colors.to_rgba(COLORS[c], 0.35), edgecolor=COLORS[c],
                     label=f"{c}: {int(masks[c].sum()):,} voxels; shows {SHOWS[c]}") for c in F.CROPS]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10, frameon=False)
    fig.suptitle(f"Stage 145's crops on test subject {subject} (burden at the 90th percentile), 64³ bank", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96), h_pad=2.5)
    out = HERE / "render_crops" / "crop_overlay.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print(out, slices)


if __name__ == "__main__":
    main()
