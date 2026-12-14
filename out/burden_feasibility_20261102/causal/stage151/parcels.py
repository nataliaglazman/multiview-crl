"""Stage 151 (proposed): crops chosen without the factors. Two label-free parcellations of the bank's 64^3 volume.

  geometric: k-means on the coordinates of the voxels that vary across training subjects, so compact parcels of about
             equal size placed with no reference to the images' content;
  covary:    k-means on each voxel's intensity profile across training subjects (each image z-scored over the domain
             first, so a subject's gain and bias drop out; T1 and FLAIR profiles side by side, top components), so
             voxels that change together are grouped, whatever drives them.

No factor and no label is read. Writes parcels.npz (int maps, -1 outside the domain) and render/parcels.png.

  python parcels.py [--k 16] [--subjects 1000]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage137"))
import crop_gate as G  # noqa: E402

SEED = 151
COMPONENTS = 30


def load(view, subjects):
    return np.asarray(np.load(G.BANK / f"train_{G.VIEWS[view]}.npy", mmap_mode="r")[:subjects], np.float32)


def domain(images):
    """Voxels whose intensity varies across training subjects in either view."""
    sd = np.maximum(*(x.std(0) for x in images.values()))
    return sd > 0.02 * sd.max()


def geometric(dom, k):
    from sklearn.cluster import KMeans

    xyz = np.argwhere(dom).astype(np.float64)
    labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(xyz)
    out = np.full(dom.shape, -1, np.int16)
    out[dom] = labels
    return out


def covary(images, dom, k):
    from sklearn.cluster import KMeans

    parts = []
    for x in images.values():
        v = x[:, dom].astype(np.float64)
        v = (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True)  # each subject z-scored: gain and bias drop out
        v -= v.mean(0)
        v /= np.maximum(v.std(0), 1e-8)
        _, s, vt = np.linalg.svd(v, full_matrices=False)
        parts.append((vt[:COMPONENTS] * s[:COMPONENTS, None]).T)  # voxels x components
    emb = np.concatenate(parts, 1)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(emb)
    out = np.full(dom.shape, -1, np.int16)
    out[dom] = labels
    return out


def render(maps, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = np.asarray(np.load(G.BANK / "test_t1_04.npy", mmap_mode="r")[850], np.float32)
    head = img != 0
    lo, hi = np.percentile(img[head], [1, 99])
    gray = matplotlib.colormaps["gray"].copy()
    gray.set_bad("black")
    planes = (("axial", 2, 39), ("coronal", 1, 26), ("sagittal", 0, 40))
    fig, axes = plt.subplots(len(maps), 3, figsize=(12, 4.3 * len(maps)))
    for row, (name, m) in enumerate(maps.items()):
        k = int(m.max()) + 1
        colors = matplotlib.colormaps["tab20"](np.arange(k) % 20)
        sizes = np.bincount(m[m >= 0], minlength=k)
        for col, (plane, axis, index) in enumerate(planes):
            ax = axes[row, col]
            sl = lambda a: np.rot90(np.take(a, index, axis=axis))  # noqa: E731
            ax.imshow(np.ma.masked_where(~sl(head), sl(img)), cmap=gray, vmin=lo, vmax=hi, interpolation="nearest")
            lab = sl(m)
            over = np.zeros(lab.shape + (4,))
            over[lab >= 0] = colors[lab[lab >= 0]]
            over[..., 3] = np.where(lab >= 0, 0.45, 0)
            ax.imshow(over, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{plane} (slice {index})", fontsize=11)
            if col == 0:
                ax.set_ylabel(f"{name}\n{k} parcels, {sizes.min():,}–{sizes.max():,} voxels", fontsize=11)
    fig.suptitle("Label-free crops over test subject 850 (T1): each colour is one parcel", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--subjects", type=int, default=1000)
    args = parser.parse_args()
    images = {v: load(v, args.subjects) for v in G.VIEWS}
    dom = domain(images)
    maps = {"geometric": geometric(dom, args.k), "covary": covary(images, dom, args.k)}
    np.savez(HERE / "parcels.npz", domain=dom, **maps)
    for name, m in maps.items():
        sizes = np.bincount(m[m >= 0])
        print(f"{name}: {len(sizes)} parcels, voxels {sizes.min()}–{sizes.max()} (median {int(np.median(sizes))}); "
              f"domain {int(dom.sum())} voxels")
    render(maps, HERE / "render" / "parcels.png")


if __name__ == "__main__":
    main()
