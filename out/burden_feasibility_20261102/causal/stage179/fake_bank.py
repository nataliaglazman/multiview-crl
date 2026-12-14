"""Stage 179's PC check (no ADNI data): a fake bank with the ADNI 2 mm bank's layout and shapes (96^3 float16, image and
residual per view, train/val/test splits, ids) and a 16-parcel int map (-1 outside), so the trainer's --real path with
--parcel-batches --readout dense can run on the PC before any cluster job. The images are smooth random fields inside
a brain-sized sphere, with one shared field per subject in both views (something to match); nothing here is ADNI.

    python fake_bank.py OUT_DIR [--train 64] [--val 32] [--test 16]
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage

SIZE = 96


def sphere(radius=40):
    g = np.indices((SIZE,) * 3) - (SIZE - 1) / 2
    return np.sqrt((g ** 2).sum(0)) <= radius


def parcels(inside):
    """16 parcels: the 8 octants, each split into an inner and an outer shell; -1 outside."""
    g = np.indices((SIZE,) * 3) - (SIZE - 1) / 2
    octant = (g[0] > 0) * 4 + (g[1] > 0) * 2 + (g[2] > 0)
    shell = np.sqrt((g ** 2).sum(0)) > 26
    labels = (octant * 2 + shell).astype(np.int16)
    labels[~inside] = -1
    return labels


def make(out, n_train, n_val, n_test, seed=179):
    rng = np.random.default_rng(seed)
    inside = sphere()
    out.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        arrays = {k: np.zeros((n, SIZE, SIZE, SIZE), np.float16) for k in ("t1", "flair", "t1_res", "flair_res")}
        for i in range(n):
            shared = ndimage.gaussian_filter(rng.standard_normal((SIZE,) * 3), 4)
            for k in ("t1", "flair"):
                own = ndimage.gaussian_filter(rng.standard_normal((SIZE,) * 3), 2)
                img = (3 * shared + own) * inside
                arrays[k][i] = img
                arrays[f"{k}_res"][i] = (img - img[inside].mean()) * inside
        for k, a in arrays.items():
            np.save(out / f"{split}_{k}.npy", a)
        np.save(out / f"{split}_ids.npy", np.array([f"FAKE_{split}_{i:04d}" for i in range(n)]))
    np.savez(out / "parcels.npz", GEO16=parcels(inside))
    print(f"fake bank in {out}: train {n_train}, val {n_val}, test {n_test}; parcels {out / 'parcels.npz'} (GEO16)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--train", type=int, default=64)
    p.add_argument("--val", type=int, default=32)
    p.add_argument("--test", type=int, default=16)
    a = p.parse_args()
    make(a.out, a.train, a.val, a.test)
