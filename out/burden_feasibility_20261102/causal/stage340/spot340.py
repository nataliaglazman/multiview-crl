"""Stage 340 (rules: NOTES.md): a 3 mm spot planted in the real 1 mm scans; can a reader trained with labels find it?

  python spot340.py place OUT.json --adni A [--procs 16]            the place, and how strong real small lesions are (training people only)
  python spot340.py read OUT.json --adni A --place PLACE.json       the five strengths, sharp and blurred
Outputs are group results only. Scans are read, never written.
"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.stats import norm

import window330 as W

SEED, CLEAR, NEAR, SHARES = 340, 9.5, 2.5, (0.95, 0.90, 0.85)
SMALL = (8, 60)
STRENGTHS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
MIX = (0.0, 0.5, 0.9, 0.99, 1.0)
ALPHAS = np.logspace(-7, 0, 15)
SIGN = {"t1": -1.0, "flair": 1.0}
CUBE = 4  # voxels each side of the centre


def ball(width=3.0, reach=2, fine=20):
    """Share of each voxel inside a ball centred on the middle voxel."""
    t = (np.arange((2 * reach + 1) * fine) + 0.5) / fine - reach - 0.5
    inside = (t[:, None, None] ** 2 + t[None, :, None] ** 2 + t[None, None] ** 2) <= (width / 2) ** 2
    n = 2 * reach + 1
    return inside.reshape(n, fine, n, fine, n, fine).mean((1, 3, 5))


# --- the place and the real lesions ---------------------------------------------------------------------------------------


def white_floor(x):
    """The T1 value above which a brain voxel is in the brightest of three k-means classes."""
    v = np.sort(x[x != 0].astype(np.float64)[::7])
    total = np.concatenate([[0], np.cumsum(v)])
    centres = np.percentile(v, [15, 50, 85])
    for _ in range(100):
        cut = [0, *np.searchsorted(v, (centres[1:] + centres[:-1]) / 2), len(v)]
        new = np.array([(total[b] - total[a]) / max(b - a, 1) for a, b in zip(cut, cut[1:])])
        if np.allclose(new, centres, atol=1e-6):
            break
        centres = new
    return (centres[1] + centres[2]) / 2


def count_white(job):
    path, rows = job
    scans, total = np.load(path, mmap_mode="r"), 0
    for r in rows:
        x = np.asarray(scans[r], dtype=np.float32)
        total = total + (x > white_floor(x)).astype(np.int32)
    return total


def lesions(job):
    """Per person: how many small bright groups, and their median contrast in FLAIR and T1."""
    paths, rows, deep = job
    t1, flair = (np.load(p, mmap_mode="r") for p in paths)
    out = []
    for r in rows:
        a, b = (np.where(deep, np.asarray(s[r], dtype=np.float32), 0) for s in (t1, flair))
        ok = deep & (a != 0) & (b != 0)
        ma, mb = np.median(a[ok]), np.median(b[ok])
        spread = 1.4826 * np.median(np.abs(b[ok] - mb))
        label, n = nd.label(ok & (b > mb + 3 * spread))
        size = np.bincount(label.ravel(), minlength=n + 1)
        keep = [i for i in range(1, n + 1) if SMALL[0] <= size[i] <= SMALL[1]]
        f = [b[label == i].mean() - mb for i in keep]
        t = [ma - a[label == i].mean() for i in keep]
        out.append((len(keep), np.median(f) if f else np.nan, np.median(t) if t else np.nan, spread))
    return out


def place(out, adni, procs):
    bank = adni / "bank_n4_192"
    n = len(np.load(bank / "train_ids.npy", allow_pickle=True))
    chunks = np.array_split(np.arange(n), procs * 4)
    paths = [str(bank / f"train_{v}.npy") for v in ("t1", "flair")]
    with Pool(procs) as pool:
        share = sum(pool.imap_unordered(count_white, [(paths[0], c) for c in chunks])) / n
        deep = nd.binary_erosion(share >= 0.9, iterations=2)
        print(f"white matter in 90% of {n} people, 2 voxels in: {int(deep.sum())} voxels", flush=True)
        people = np.array([p for part in pool.imap(lesions, [(paths, c, deep) for c in chunks]) for p in part])
    grid = np.mgrid[-3:4, -3:4, -3:4]
    lowest = nd.minimum_filter(share, footprint=(grid**2).sum(0) <= NEAR**2)
    for want in SHARES:
        room = {}
        for i in range(16):
            _, mask = W.region_mask(16, f"g{i:02d}")
            at = np.argwhere((nd.distance_transform_edt(mask) >= CLEAR) & (lowest >= want))
            if len(at):
                room[f"g{i:02d}"] = at
        if room:
            break
    else:
        raise SystemExit("NO REGION HAS ROOM")
    draw = np.random.default_rng(SEED)
    region = sorted(room)[draw.integers(len(room))]
    voxel = room[region][draw.integers(len(room[region]))]
    has = people[people[:, 0] > 0]
    quart = lambda x: [float(q) for q in np.percentile(x, [25, 50, 75])]
    result = {
        "people": n, "share": want, "room": {k: len(v) for k, v in room.items()}, "region": region, "voxel": [int(v) for v in voxel],
        "share_at_voxel": float(share[tuple(voxel)]), "lowest_near": float(lowest[tuple(voxel)]), "deep_voxels": int(deep.sum()),
        "people_with_small_lesions": len(has), "lesions_per_person": quart(people[:, 0]), "flair": quart(has[:, 1]), "t1": quart(has[:, 2]),
        "flair_white_spread": quart(people[:, 3]),
    }
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


# --- the reader ---------------------------------------------------------------------------------------------------------------


def people_of(adni):
    """Rows of the banks: train, then the 431 others. The value that sets the spot, and its own part."""
    volume = {r["subject"]: float(r["mask_ml_t1"]) for r in csv.DictReader(open(adni / "bank_n4_64/manifest.csv"))}
    ids = {s: np.load(adni / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")}
    n = len(ids["train"])
    v = np.array([volume[i] for s in ids for i in ids[s]])
    own = np.random.default_rng(SEED).standard_normal(len(v))
    v, own = ((x - x[:n].mean()) / x[:n].std() for x in (v, own))
    value = 0.6 * v + 0.8 * own
    return n, v, own, (value - value[:n].mean()) / value[:n].std()


def kernel_parts(x, n):
    x = x - x[:n].mean(0)
    k = x @ x[:n].T
    return k / (np.trace(k[:n]) / n)


def fit(cube, region, y, n, mixes, folds=5):
    """Predictions for the people after row n; the cube's weight and the ridge strength by cross-validation in the first n."""
    parts = np.array_split(np.random.default_rng(0).permutation(n), folds)
    best = (np.inf,)
    for m in mixes:
        k = (m * cube + (1 - m) * region)[:n]
        errors = np.zeros(len(ALPHAS))
        for held in parts:
            rest = np.setdiff1d(np.arange(n), held)
            values, vectors = np.linalg.eigh(k[np.ix_(rest, rest)])
            centre = y[rest].mean()
            ty, tk = vectors.T @ (y[rest] - centre), k[np.ix_(held, rest)] @ vectors
            for a, alpha in enumerate(ALPHAS):
                errors[a] += ((y[held] - centre - tk @ (ty / (np.maximum(values, 0) + alpha))) ** 2).sum()
        a = int(errors.argmin())
        if errors[a] < best[0]:
            best = (errors[a], m, ALPHAS[a])
    _, m, alpha = best
    k = m * cube + (1 - m) * region
    centre = y[:n].mean()
    return centre + k[n:] @ np.linalg.solve(k[:n] + alpha * np.eye(n), y[:n] - centre), m, float(alpha)


def r2(y, p, rows):
    """R2 for each row of resampled people."""
    y, p = y[rows], p[rows]
    return 1 - ((y - p) ** 2).sum(-1) / ((y - y.mean(-1, keepdims=True)) ** 2).sum(-1)


def interval(d):
    return [float(d[0]), *(float(q) for q in np.percentile(d[1:], [2.5, 97.5]))]


def read(out, adni, place_file):
    spot = json.loads(place_file.read_text())
    region, voxel = spot["region"], np.array(spot["voxel"])
    n, volume, own, value = people_of(adni)
    amount = norm.cdf(value)
    _, mask = W.region_mask(16, region)
    box = W.box_of(mask)
    inside, at = mask[box], voxel - [s.start for s in box]
    shape = ball()
    here = tuple(slice(a - 2, a + 3) for a in at)
    cube = tuple(slice(a - CUBE, a + CUBE + 1) for a in at)
    assert inside[cube].all()
    y = own[n:]
    rows = np.vstack([np.arange(len(y)), np.random.default_rng(1).integers(len(y), size=(1000, len(y)))])
    result = {"spot": spot, "people": [n, len(y)], "reads": {}, "gaps": {}}
    kept = {}
    for view in ("t1", "flair"):
        clean = np.concatenate([np.load(W.cut_file(adni / "stage330/boxes", 16, region, s, view)) for s in ("train", "val", "test")])
        assert len(clean) == len(own)
        first = 0
        for s in ("train", "val", "test"):  # the cuts are the bank's own voxels
            whole = np.load(adni / f"bank_n4_192/{s}_{view}.npy", mmap_mode="r")
            for r in (0, len(whole) // 2, len(whole) - 1):
                assert np.array_equal(clean[first + r][inside], np.asarray(whole[r])[mask]), "GATE: the cut is not the bank's"
            first += len(whole)
        for c in STRENGTHS:
            x = clean.copy()
            full = SIGN[view] * c * spot[view][1]
            x[(slice(None), *here)] = (x[(slice(None), *here)].astype(np.float32) + full * amount[:, None, None, None] * shape).astype(x.dtype)
            same = x == clean
            same[(slice(None), *here)] |= shape > 0
            assert same.all(), "GATE: a voxel outside the spot changed"
            del same
            for kind in ("sharp", "blurred"):
                if kind == "blurred":
                    for i in range(len(x)):
                        x[i] = W.blurred(x[i])
                big = kernel_parts(x[:, inside].astype(np.float32), n)
                small = kernel_parts(x[(slice(None), *cube)].reshape(len(x), -1).astype(np.float64), n)
                name = f"{view}; {kind}; {c:.1f}"
                p, m, alpha = fit(small, big, own, n, MIX)
                alone, _, _ = fit(small, big, own, n, (0.0,))
                kept[name] = r2(y, p, rows)
                result["reads"][name] = {"r2": interval(kept[name]), "cube_weight": m, "ridge": alpha, "region_alone": interval(r2(y, alone, rows))}
                print(name, result["reads"][name], flush=True)
            del x
        for c in STRENGTHS[1:]:
            result["gaps"][f"{view}; {c:.1f}"] = interval(kept[f"{view}; sharp; {c:.1f}"] - kept[f"{view}; blurred; {c:.1f}"])
    for name, columns in (("the spot's value alone", [amount]), ("the spot's value and brain volume", [amount, volume])):
        a = np.column_stack([np.ones(len(own)), *columns])
        result[name] = interval(r2(y, a[n:] @ np.linalg.lstsq(a[:n], own[:n], rcond=None)[0], rows))
    out.write_text(json.dumps(result, indent=1) + "\n")
    rule(result)


def rule(r):
    get = lambda v, k, c: r["reads"][f"{v}; {k}; {c:.1f}"]["r2"]
    show = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    print("\nRULES\nnothing planted: " + ", ".join(f"{v} {k} {get(v, k, 0)[0]:.3f}" for v in SIGN for k in ("sharp", "blurred")))
    if max(get(v, k, 0)[0] for v in SIGN for k in ("sharp", "blurred")) > 0.05:
        return print("A GATE FAILS: NOTHING IS READ")
    print("the most a reader could get:", show(r["the spot's value alone"]), "from the spot alone,", show(r["the spot's value and brain volume"]), "with brain volume")
    print("strength | T1 sharp | T1 blurred | FLAIR sharp | FLAIR blurred")
    for c in STRENGTHS[1:]:
        print(f"{c:.0%} | " + " | ".join(show(get(v, k, c)) for v in SIGN for k in ("sharp", "blurred")))
    good = [c for c in STRENGTHS[1:] if min(get(v, "sharp", c)[0] for v in SIGN) >= 0.50]
    if not good:
        return print("STOP: no strength up to a typical real lesion reads .50 in both sharp scans")
    print(f"PICK: {good[0]:.0%} of a real small lesion")
    for v in SIGN:
        g = r["gaps"][f"{v}; {good[0]:.1f}"]
        word = "BLURRING REMOVES IT" if g[0] >= 0.10 and g[1] > 0 else "THE INFORMATION IS STILL THERE" if g[1] > -0.10 and g[2] < 0.10 else "CANNOT TELL"
        print(f"{v}: sharp minus blurred {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]: {word}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("place", "read"))
    p.add_argument("out", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--place", type=Path)
    p.add_argument("--procs", type=int, default=16)
    a = p.parse_args()
    place(a.out, a.adni, a.procs) if a.what == "place" else read(a.out, a.adni, a.place)
