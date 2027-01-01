"""Stage 343 (rules: NOTES.md): several 3 mm spots in the real 1 mm scans, each no stronger than a typical small lesion. Can a reader trained with labels read
the amount they share?

  python spots343.py place OUT.json --adni A --lesions STAGE340_PLACE.json [--procs 16]      the region and the places (training people only)
  python spots343.py read OUT.json --adni A --place OUT_OF_PLACE.json                        1, 2, 4, 6 and 8 spots, sharp and blurred
  python spots343.py test
Uses stage 340's spot340.py and again340.py. Outputs are group results only. Scans are read, never written.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.stats import norm

import again340 as R
import spot340 as S
import window330 as W

SEED = 343
COUNTS = (0, 1, 2, 4, 6, 8)
MOST = max(COUNTS)
APART = 2 * S.CUBE + 1  # voxels, on at least one axis: the cubes around two spots share nothing
ORDERS = 300
BAR = 0.60
ALPHAS = np.logspace(-4, 2, 13)
MIXES = tuple(dict(zip(("same", "each", "region"), w)) for w in ((1, 0, 0), (0.5, 0.5, 0), (0, 1, 0), (0.9, 0, 0.1), (0, 0.9, 0.1), (0.45, 0.45, 0.1)))


def fill(at, draw):
    """The largest set of places that keep apart, over ORDERS random orders; in the order drawn."""
    best = []
    for _ in range(ORDERS):
        left, chosen = at[draw.permutation(len(at))], []
        while len(left):
            chosen.append(left[0])
            left = left[np.abs(left - left[0]).max(1) >= APART]
        if len(chosen) > len(best):
            best = chosen
    return np.array(best)


def place(out, adni, lesions, procs):
    real, bank = json.loads(lesions.read_text()), adni / "bank_n4_192"
    n = len(np.load(bank / "train_ids.npy", allow_pickle=True))
    with Pool(procs) as pool:
        share = sum(pool.imap_unordered(S.count_white, [(str(bank / "train_t1.npy"), c) for c in np.array_split(np.arange(n), procs * 4)])) / n
    grid = np.mgrid[-3:4, -3:4, -3:4]
    lowest = nd.minimum_filter(share, footprint=(grid**2).sum(0) <= S.NEAR**2)
    deep = {f"g{i:02d}": nd.distance_transform_edt(W.region_mask(16, f"g{i:02d}")[1]) >= S.CLEAR for i in range(16)}
    for want in S.SHARES:
        sets = {}
        for i, (g, inside) in enumerate(deep.items()):
            at = np.argwhere(inside & (lowest >= want))
            if len(at):
                sets[g] = fill(at, np.random.default_rng([SEED, i]))
        region = max(sorted(sets), key=lambda g: len(sets[g]), default=None)
        if region and len(sets[region]) >= MOST:
            break
    else:
        raise SystemExit(f"NO REGION HAS ROOM FOR {MOST} SPOTS")
    voxels = sets[region][:MOST]
    result = {
        "people": n, "share": want, "room": {g: len(v) for g, v in sets.items()}, "region": region, "voxels": voxels.tolist(),
        "share_at_voxels": [round(float(share[tuple(v)]), 4) for v in voxels], "t1": real["t1"], "flair": real["flair"], "lesions_per_person": real["lesions_per_person"],
    }
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


def mixed(kernels, mix):
    return sum(w * kernels[name] for name, w in mix.items() if w)


def fit(kernels, volume, y, n, folds=5):
    """Predictions for the people after row n; the mix and the ridge strength by cross-validation in the first n; brain volume is a free term."""
    z = np.column_stack([np.ones(len(y)), volume])
    parts, best = np.array_split(np.random.default_rng(0).permutation(n), folds), (np.inf,)
    for mix in MIXES:
        k, errors = mixed(kernels, mix), np.zeros(len(ALPHAS))
        for held in parts:
            ktt, kst, yt, base = R.free(k, y, z, np.setdiff1d(np.arange(n), held), held)
            values, vectors = np.linalg.eigh((ktt + ktt.T) / 2)
            ty, tk = vectors.T @ yt, kst @ vectors
            for a, alpha in enumerate(ALPHAS):
                errors[a] += ((y[held] - base - tk @ (ty / (np.maximum(values, 0) + alpha))) ** 2).sum()
        a = int(errors.argmin())
        if errors[a] < best[0]:
            best = (errors[a], mix, ALPHAS[a])
    _, mix, alpha = best
    ktt, kst, yt, base = R.free(mixed(kernels, mix), y, z, np.arange(n), np.arange(n, len(y)))
    return base + kst @ np.linalg.solve(ktt + alpha * np.eye(n), yt), mix, float(alpha)


def read(out, adni, place_file):
    spot = json.loads(place_file.read_text())
    S.SEED = SEED  # the own part's draw
    n, volume, own, value = S.people_of(adni)
    amount, y = norm.cdf(value), own[n:]
    _, mask = W.region_mask(16, spot["region"])
    box = W.box_of(mask)
    inside, shape = mask[box], S.ball()
    at = np.array(spot["voxels"]) - [s.start for s in box]
    here = [tuple(slice(a - 2, a + 3) for a in v) for v in at]
    cubes = [tuple(slice(a - S.CUBE, a + S.CUBE + 1) for a in v) for v in at]
    seen = np.zeros(inside.shape, dtype=int)
    for c in cubes:
        seen[c] += 1
    assert seen.max() == 1 and seen.sum() == len(cubes) * APART**3 and inside[seen > 0].all(), "the cubes overlap or leave the region"
    rows = np.vstack([np.arange(len(y)), np.random.default_rng(1).integers(len(y), size=(1000, len(y)))])
    result, kept = {"spots": spot, "people": [n, len(y)], "reads": {}, "gaps": {}}, {}
    for view in ("t1", "flair"):
        clean = np.concatenate([np.load(W.cut_file(adni / "stage330/boxes", 16, spot["region"], s, view)) for s in ("train", "val", "test")])
        assert len(clean) == len(own)
        first = 0
        for s in ("train", "val", "test"):
            whole = np.load(adni / f"bank_n4_192/{s}_{view}.npy", mmap_mode="r")
            for r in (0, len(whole) // 2, len(whole) - 1):
                assert np.array_equal(clean[first + r][inside], np.asarray(whole[r])[mask]), "GATE: the cut is not the bank's"
            first += len(whole)
        full = S.SIGN[view] * spot[view][1]
        for count in COUNTS:
            x, touched = clean.copy(), np.zeros(inside.shape, dtype=bool)
            for h in here[:count]:
                x[(slice(None), *h)] = (x[(slice(None), *h)].astype(np.float32) + full * amount[:, None, None, None] * shape).astype(x.dtype)
                touched[h] |= shape > 0
            assert (x[:, ~touched] == clean[:, ~touched]).all(), "GATE: a voxel outside the spots changed"
            for kind in ("sharp", "blurred"):
                if kind == "blurred":
                    for i in range(len(x)):
                        x[i] = W.blurred(x[i])
                look = [x[(slice(None), *c)].reshape(len(x), -1).astype(np.float64) for c in cubes[: count or MOST]]
                kernels = {"same": S.kernel_parts(np.mean(look, 0), n), "each": S.kernel_parts(np.hstack(look), n), "region": S.kernel_parts(x[:, inside].astype(np.float32), n)}
                p, mix, alpha = fit(kernels, volume, own, n)
                name = f"{view}; {kind}; {count}"
                kept[name] = S.r2(y, p, rows)
                result["reads"][name] = {"r2": S.interval(kept[name]), "mix": mix, "ridge": alpha}
                print(name, result["reads"][name], flush=True)
            del x
        for count in COUNTS[1:]:
            result["gaps"][f"{view}; {count}"] = S.interval(kept[f"{view}; sharp; {count}"] - kept[f"{view}; blurred; {count}"])
    a = np.column_stack([np.ones(len(own)), amount, volume])
    result["most"] = S.interval(S.r2(y, a[n:] @ np.linalg.lstsq(a[:n], own[:n], rcond=None)[0], rows))
    out.write_text(json.dumps(result, indent=1) + "\n")
    rule(result)


def rule(r):
    get = lambda v, k, c: r["reads"][f"{v}; {k}; {c}"]["r2"]
    show = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    four = [(v, k) for v in S.SIGN for k in ("sharp", "blurred")]
    print("\nRULES (a new test, after stage 340's single spot stopped twice)\nnothing planted: " + ", ".join(f"{v} {k} {get(v, k, 0)[0]:.3f}" for v, k in four))
    if max(get(v, k, 0)[0] for v, k in four) > 0.05:
        return print("A GATE FAILS: NOTHING IS READ")
    print("the most a reader could get:", show(r["most"]))
    print("spots | T1 sharp | T1 blurred | FLAIR sharp | FLAIR blurred")
    for c in COUNTS[1:]:
        print(f"{c} | " + " | ".join(show(get(v, k, c)) for v, k in four))
    good = [c for c in COUNTS[1:] if min(get(v, "sharp", c)[0] for v in S.SIGN) >= BAR]
    if not good:
        return print(f"STOP: not even {MOST} spots read {BAR:.2f} in both sharp scans")
    print(f"PICK: {good[0]} spots")
    for v in S.SIGN:
        g = r["gaps"][f"{v}; {good[0]}"]
        word = "BLURRING REMOVES IT" if g[0] >= 0.10 and g[1] > 0 else "THE INFORMATION IS STILL THERE" if g[1] > -0.10 and g[2] < 0.10 else "CANNOT TELL"
        print(f"{v}: sharp minus blurred {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]: {word}")


def test():
    """The mixed ridge against the same ridge written out feature by feature, and the places' distances."""
    g = np.random.default_rng(1)
    parts, v = [g.standard_normal((90, p)) for p in (10, 15, 20)], g.standard_normal(90)
    y = parts[0][:, 0] + parts[2][:, 1] + 2 * v + g.standard_normal(90)
    p, mix, alpha = fit(dict(zip(("same", "each", "region"), (S.kernel_parts(x, 60) for x in parts))), v, y, 60)
    columns = []
    for x, name in zip(parts, ("same", "each", "region")):
        x = x - x[:60].mean(0)
        columns.append(np.sqrt(mix[name]) * x / np.sqrt((x[:60] ** 2).sum() / 60))
    f = np.column_stack([*columns, np.ones(90), v])
    w = np.linalg.solve(f[:60].T @ f[:60] + np.diag([alpha] * 45 + [0, 0]), f[:60].T @ y[:60])
    assert np.allclose(f[60:] @ w, p, atol=1e-8), np.abs(f[60:] @ w - p).max()
    spots = fill(np.argwhere(np.ones((20, 20, 20))), np.random.default_rng(0))
    assert len(spots) >= 8 and all(np.abs(a - b).max() >= APART for i, a in enumerate(spots) for b in spots[:i])
    print("tests pass; the ridge test used", mix, alpha)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("place", "read", "test"))
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--adni", type=Path)
    p.add_argument("--lesions", type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--procs", type=int, default=16)
    a = p.parse_args()
    test() if a.what == "test" else place(a.out, a.adni, a.lesions, a.procs) if a.what == "place" else read(a.out, a.adni, a.place)
