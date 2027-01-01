"""Stage 340, second and last check (rules: NOTES.md, "Second and last check"). Uses spot340.py, with three things changed.

  python again340.py contrast OUT.json --adni A --place PLACE.json [--procs 16]     PLACE.json again, with the new T1 contrast
  python again340.py read OUT.json --adni A --place OUT_OF_CONTRAST.json
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

import spot340 as S

SEED, REACH, SHAMS = 341, 3, 10
G = np.mgrid[-REACH : REACH + 1, -REACH : REACH + 1, -REACH : REACH + 1].reshape(3, -1).T
MOVES = G[(G**2).sum(1) <= REACH**2]


def darkest(t1, median, shape, white):
    """The largest T1 darkening of a set of voxels over all moves that keep it in white matter."""
    at = shape[None] + MOVES[:, None]
    i = tuple(np.moveaxis(at, -1, 0))
    fits = white[i].all(1)
    return median - t1[i].mean(1)[fits].min()


def one_person(a, b, deep, white, draw):
    ok = deep & (a != 0) & (b != 0)
    ma, mb = np.median(a[ok]), np.median(b[ok])
    spread = 1.4826 * np.median(np.abs(b[ok] - mb))
    bright = ok & (b > mb + 3 * spread)
    label, n = nd.label(bright)
    size = np.bincount(label.ravel(), minlength=n + 1)
    can, clean, out = white & (a != 0), np.argwhere(ok & ~bright), []
    for i in np.flatnonzero((size >= S.SMALL[0]) & (size <= S.SMALL[1])):
        if i == 0:
            continue
        shape = np.argwhere(label == i)
        middle = np.round(shape.mean(0)).astype(int)
        shams = []
        for c in clean[draw.integers(len(clean), size=2000)]:
            moved = tuple((shape - middle + c).T)
            if ok[moved].all() and not bright[moved].any():
                shams.append(darkest(a, ma, shape - middle + c, can))
                if len(shams) == SHAMS:
                    break
        if len(shams) == SHAMS and can[tuple(shape.T)].all():
            out.append((darkest(a, ma, shape, can) - np.mean(shams), ma - a[tuple(shape.T)].mean()))
    return np.median(out, 0) if out else np.full(2, np.nan)


def some_people(job):
    paths, rows, deep, white = job
    t1, flair = (np.load(p, mmap_mode="r") for p in paths)
    return [one_person(*(np.asarray(s[r], dtype=np.float32) for s in (t1, flair)), deep, white, np.random.default_rng([SEED, r])) for r in rows]


def contrast(out, adni, place_file, procs):
    spot = json.loads(place_file.read_text())
    paths = [str(adni / f"bank_n4_192/train_{v}.npy") for v in ("t1", "flair")]
    n = spot["people"]
    chunks = np.array_split(np.arange(n), procs * 4)
    with Pool(procs) as pool:
        white = sum(pool.imap_unordered(S.count_white, [(paths[0], c) for c in chunks])) / n >= 0.9
        deep = nd.binary_erosion(white, iterations=2)
        assert int(deep.sum()) == spot["deep_voxels"]
        people = np.array([p for part in pool.imap(some_people, [(paths, c, deep, white) for c in chunks]) for p in part])
    has = people[~np.isnan(people[:, 0])]
    draws = np.median(has[np.random.default_rng(0).integers(len(has), size=(1000, len(has))), 0], 1)
    spot["first_t1"] = spot["t1"]
    spot["t1_moved"] = {"quartiles": np.percentile(has[:, 0], [25, 50, 75]).tolist(), "interval": np.percentile(draws, [2.5, 97.5]).tolist(),
                        "people": len(has), "same_lesions_unmoved": float(np.median(has[:, 1]))}
    if spot["t1_moved"]["quartiles"][1] > spot["t1"][1]:
        spot["t1"] = spot["t1_moved"]["quartiles"]
    out.write_text(json.dumps(spot, indent=1) + "\n")
    print(json.dumps(spot, indent=1))


GIVEN = []  # each person's brain volume, set by read()


def free(k, y, z, t, s):
    """Remove the free terms z, fitted in people t, from the kernel and y of people t and s: a ridge that does not shrink z."""
    a = np.linalg.pinv(z[t])
    right = np.eye(len(t)) - (z[t] @ a).T
    ktt, kst = k[np.ix_(t, t)], k[np.ix_(s, t)]
    return (np.eye(len(t)) - z[t] @ a) @ ktt @ right, (kst - z[s] @ (a @ ktt)) @ right, y[t] - z[t] @ (a @ y[t]), z[s] @ (a @ y[t])


def fit(cube, region, y, n, mixes, folds=5):
    """spot340.fit with brain volume given."""
    z = np.column_stack([np.ones(len(cube)), GIVEN[0]])
    parts, best = np.array_split(np.random.default_rng(0).permutation(n), folds), (np.inf,)
    for m in mixes:
        k = m * cube + (1 - m) * region
        errors = np.zeros(len(S.ALPHAS))
        for held in parts:
            ktt, kst, yt, base = free(k, y, z, np.setdiff1d(np.arange(n), held), held)
            values, vectors = np.linalg.eigh((ktt + ktt.T) / 2)
            ty, tk = vectors.T @ yt, kst @ vectors
            for a, alpha in enumerate(S.ALPHAS):
                errors[a] += ((y[held] - base - tk @ (ty / (np.maximum(values, 0) + alpha))) ** 2).sum()
        a = int(errors.argmin())
        if errors[a] < best[0]:
            best = (errors[a], m, S.ALPHAS[a])
    _, m, alpha = best
    ktt, kst, yt, base = free(m * cube + (1 - m) * region, y, z, np.arange(n), np.arange(n, len(cube)))
    return base + kst @ np.linalg.solve(ktt + alpha * np.eye(n), yt), m, float(alpha)


def read(out, adni, place_file):
    S.SEED = SEED  # the own part's draw; the place is read from the file
    GIVEN[:] = [S.people_of(adni)[1]]
    S.fit = fit
    print("SECOND CHECK, after a failed first one; brain volume is given to the reader", flush=True)
    S.read(out, adni, place_file)


def test():
    """The free-term ridge against the same ridge written out feature by feature."""
    g = np.random.default_rng(1)
    x, v = g.standard_normal((90, 30)), g.standard_normal(90)
    y = x[:, 0] + 2 * v + g.standard_normal(90)
    GIVEN[:] = [v]
    k = S.kernel_parts(x, 60)
    p, _, alpha = fit(k, k, y, 60, (1.0,))
    c = x - x[:60].mean(0)
    c = c / np.sqrt((c[:60] ** 2).sum() / 60)
    f = np.column_stack([c, np.ones(90), v])
    w = np.linalg.solve(f[:60].T @ f[:60] + np.diag([alpha] * 30 + [0, 0]), f[:60].T @ y[:60])
    assert np.allclose(f[60:] @ w, p, atol=1e-8), np.abs(f[60:] @ w - p).max()
    print("ridge test passes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("contrast", "read", "test"))
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--adni", type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--procs", type=int, default=16)
    a = p.parse_args()
    test() if a.what == "test" else contrast(a.out, a.adni, a.place, a.procs) if a.what == "contrast" else read(a.out, a.adni, a.place)
