"""Stage 318, on the PC: are stage 305's 16 regions the same when k-means starts elsewhere? Stage 156 cut them once, with seed 156. The same
command on the same voxels with other seeds; regions matched one to one by overlap, with the stored cut and with its left-right mirror image.
Only the parcel map is used: no scan, no person.

  python cuts318.py cut OUT.npy SEED            python cuts318.py compare OUT.json CUT.npy...
"""
import json
import sys
from pathlib import Path

import numpy as np

STORED = Path(__file__).resolve().parent.parent / "stage305" / "geo16.npz"
K, SEED, VOXEL = 16, 156, 2.0  # stage 156's; mm


def cut(xyz, seed, k=K):
    from sklearn.cluster import KMeans

    fit = KMeans(k, n_init=10, random_state=seed).fit(xyz)  # stage 156's region_adni.geometric
    return fit.labels_, float(fit.inertia_)


def matched(a, b, k=K):
    """b's regions matched one to one to a's: each of a's regions' Dice with its partner, and the partner's number."""
    from scipy.optimize import linear_sum_assignment

    both = np.zeros((k, k))
    np.add.at(both, (a, b), 1)
    dice = 2 * both / (both.sum(1)[:, None] + both.sum(0)[None])
    i, j = linear_sum_assignment(-dice)
    return dice[i, j], j


def centres(xyz, lab, k=K):
    return np.array([xyz[lab == i].mean(0) for i in range(k)])


def mirrored(mask, xyz, lab):
    """The cut's left-right mirror image on the same voxels: its centres reflected in the plane that best maps the brain onto itself (the first
    axis runs from side to side), then every voxel to its nearest centre, as k-means assigns them."""
    def overlap(c):
        x = c - xyz[:, 0]
        ok = (x >= 0) & (x < len(mask))
        return mask[x[ok].astype(int), xyz[ok, 1].astype(int), xyz[ok, 2].astype(int)].sum() / len(xyz)

    twice = round(2 * xyz[:, 0].mean())
    plane = max(range(twice - 4, twice + 5), key=overlap)
    c = centres(xyz, lab)
    c[:, 0] = plane - c[:, 0]
    return np.argmin(((xyz[:, None] - c[None]) ** 2).sum(-1), 1), float(overlap(plane))


def main():
    stored = np.load(STORED)["GEO16"]
    xyz = np.argwhere(stored >= 0).astype(np.float64)
    if sys.argv[1] == "cut":
        lab, inertia = cut(xyz, int(sys.argv[3]))
        np.save(sys.argv[2], np.r_[lab.astype(np.float64), inertia])
        return print("CUT", sys.argv[3], round(inertia))
    a = stored[stored >= 0].astype(int)
    size = np.bincount(a, minlength=K)
    own = float(((xyz - centres(xyz, a)[a]) ** 2).sum())
    out = {"voxels": len(a), "sizes": size.tolist(), "stored inertia": own, "width mm": float(np.mean(np.cbrt(size * VOXEL**3))), "cuts": {}}
    mirror, out["brain on its mirror image"] = mirrored(stored >= 0, xyz, a)
    labs = {}
    for f in sys.argv[3:]:
        x = np.load(f)
        name, b = Path(f).stem, x[:-1].astype(int)
        labs[name] = b
        dice, j = matched(a, b)
        moved = np.linalg.norm(centres(xyz, a) - centres(xyz, b)[j], axis=1) * VOXEL
        out["cuts"][name] = {"inertia over stored": x[-1] / own, "dice": dice.tolist(), "kept": float(np.mean(j[a] == b)), "centre moved mm": moved.tolist(),
                             "dice with mirror image": matched(mirror, b)[0].tolist()}
    names = [n for n in labs if n != f"s{SEED}"]
    pairs = [float(np.median(matched(labs[p], labs[q])[0])) for i, p in enumerate(names) for q in names[i + 1 :]]
    out["between other cuts"] = {"pairs": len(pairs), "median dice": float(np.median(pairs)), "range": [min(pairs), max(pairs)]}
    Path(sys.argv[2]).write_text(json.dumps(out))
    print(f"{len(a)} voxels; regions of {size.min()} to {size.max()} voxels, about {out['width mm']:.0f} mm wide")
    for n, c in out["cuts"].items():
        d, m = np.array(c["dice"]), np.array(c["dice with mirror image"])
        print(f"{n}: spread {c['inertia over stored']:.4f} of the stored cut's; Dice median {np.median(d):.3f}, lowest {d.min():.3f}, highest {d.max():.3f}; "
              f"voxels in the matched region {c['kept']:.3f}; centres moved {np.median(c['centre moved mm']):.1f} mm (largest {max(c['centre moved mm']):.1f}); "
              f"with the stored cut's mirror image: median {np.median(m):.3f}, lowest {m.min():.3f}")
    print("other cuts with each other, median Dice:", {k: np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3) for k, v in out["between other cuts"].items()})
    other = np.array([out["cuts"][n]["dice"] for n in names])
    print("each stored region's Dice over the other cuts, median (lowest):", " ".join(f"g{i:02d} {np.median(other[:, i]):.2f} ({other[:, i].min():.2f})" for i in range(K)))


if __name__ == "__main__":
    main()
