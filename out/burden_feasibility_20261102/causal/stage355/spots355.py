"""Stage 355 (rules: NOTES.md): 8 mm spots of known strength in the real 2 mm ADNI scans. Can a reader trained with labels read the amount they share?

  python spots355.py place OUT.json --adni A --small STAGE340_PLACE.json [--procs 16]    how strong real 8 mm lesions are, and the 32 places (training people only)
  python spots355.py draw OUT_DIR --adni A --place PLACE.json [--procs 16]               each scan's scaling and the balls' shares of its 2 mm voxels (per person: stays on the cluster)
  python spots355.py read OUT.json --adni A --place PLACE.json --draw DIR                0, 4, 8, 16 and 32 spots
  python spots355.py bank OUT_BANK --adni A --place PLACE.json --draw DIR --spots K [--times 4] [--reads READ.json]     the pilot's scans, and their gates
  python spots355.py test
Uses stage 340's spot340.py, stage 343's spots343.py and stage 330's window330.py as they are. What is printed or written to .json is about groups. The banks are read, never written.
"""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.stats import norm

import spot340 as S
import spots343 as R
import window330 as W

SEED, SPLITS, VIEWS = 355, ("train", "val", "test"), ("t1", "flair")
SIZES, ENOUGH = (134, 536), 100  # voxels of 1 mm in a lesion about 8 mm wide; people who must have one
WIDTH, REACH, WHITE, APART, MOST, ORDERS = 8.0, 4, 5, 10.0, 32, 300
COUNTS, BAR, NOTHING = (0, 4, 8, 16, 32), 0.60, 0.05
HALF = 3  # the reader's cube: 2 mm voxels each side of the centre
SIDE, OFF, NEAR, FEW = 2 * HALF + 1, 0.01, 1e-3, 100  # how far a rebuilt or drawn voxel, and a repeated read, may be off; voxels of a view that may be brain in one bank only


def refuse(why):
    raise SystemExit(f"REFUSED: {why}")


# --- the lesions and the places --------------------------------------------------------------------------------------


def t1_spread(job):
    """Stage 340's robust SD of the white matter, for T1."""
    paths, rows, deep = job
    t1, flair = (np.load(p, mmap_mode="r") for p in paths)
    out = []
    for r in rows:
        a = np.asarray(t1[r], dtype=np.float32)[deep]
        a = a[(a != 0) & (np.asarray(flair[r])[deep] != 0)]
        out.append(1.4826 * np.median(np.abs(a - np.median(a))))
    return out


def fill(at, draw, most=MOST):
    """The first of ORDERS random orders that holds `most` places APART mm apart: its first ones, in the order drawn. Otherwise the largest set found."""
    best, tried = np.empty((0, 3), int), 0
    while tried < ORDERS and len(at):
        tried += 1
        left, chosen = at[draw.permutation(len(at))], []
        while len(left) and len(chosen) < most:
            chosen.append(left[0])
            left = left[((left - left[0]) ** 2).sum(1) >= APART**2]
        if len(chosen) > len(best):
            best = np.array(chosen)
        if len(best) == most:
            break
    return best, tried


def place(out, adni, small, procs):
    bank, first = adni / "bank_n4_192", json.loads(small.read_text())
    n = len(np.load(bank / "train_ids.npy", allow_pickle=True))
    chunks, paths = np.array_split(np.arange(n), procs * 4), [str(bank / f"train_{v}.npy") for v in VIEWS]
    S.SMALL = SIZES  # before the workers start: they inherit it
    with Pool(procs) as pool:
        share = sum(pool.imap_unordered(S.count_white, [(paths[0], c) for c in chunks])) / n
        deep = nd.binary_erosion(share >= 0.9, iterations=2)
        people = np.array([p for part in pool.imap(S.lesions, [(paths, c, deep) for c in chunks]) for p in part])
        spread = np.concatenate(pool.map(t1_spread, [(paths, c, deep) for c in chunks]))
    has = people[people[:, 0] > 0]
    quart = lambda x: [float(q) for q in np.percentile(x, [25, 50, 75])] if len(x) else None
    result = {
        "people": n, "deep_voxels": int(deep.sum()), "lesion_voxels": SIZES, "people_with_such_lesions": len(has), "lesions_per_person": quart(people[:, 0]),
        "lesions_flair": quart(has[:, 1]), "lesions_t1": quart(has[:, 2]), "white_spread_flair": quart(people[:, 3]), "white_spread_t1": quart(spread),
    }
    enough = len(has) >= ENOUGH
    result["contrast_from"] = "lesions of 134 to 536 voxels" if enough else "stage 340's small lesions"
    result["t1"], result["flair"] = (result["lesions_t1"], result["lesions_flair"]) if enough else (first["t1"], first["flair"])  # quartiles; the middle one is the full amount
    print(json.dumps(result, indent=1), flush=True)
    grid = np.mgrid[-WHITE : WHITE + 1, -WHITE : WHITE + 1, -WHITE : WHITE + 1]
    lowest, draw, result["tries"] = nd.minimum_filter(share, footprint=(grid**2).sum(0) <= WHITE**2), np.random.default_rng(SEED), {}
    for want in S.SHARES:
        at = np.argwhere(lowest >= want)
        voxels, tried = fill(at, draw)
        result["tries"][str(want)] = {"possible_centres": len(at), "orders": tried, "places": len(voxels)}
        if len(voxels) == MOST:
            break
    result.update(share=want, voxels=voxels.tolist(), share_at_voxels=[round(float(share[tuple(v)]), 4) for v in voxels], lowest_near=[round(float(lowest[tuple(v)]), 4) for v in voxels])
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("tries", "share", "voxels", "share_at_voxels", "lowest_near")}))
    if min(result["t1"][1], result["flair"][1]) <= 0:
        return print("STOP: a median lesion has the wrong sign")
    if len(voxels) < MOST:
        return print(f"STOP: {len(voxels)} places fit, {MOST} are needed")
    print("PLACE DONE")


# --- the drawing -----------------------------------------------------------------------------------------------------


def corners(voxels):
    """The first 2 mm voxel of the cube around each place. 2 mm voxel i covers 1 mm voxels 2i + offset and the next."""
    return (np.asarray(voxels) - W.OFFSETS) // 2 - HALF


def balls_of(voxels):
    """Each place's ball in the 1 mm voxels of its cube."""
    out, shape = np.zeros((len(voxels),) + (2 * SIDE,) * 3, np.float32), S.ball(WIDTH, REACH)
    for k, (v, c) in enumerate(zip(voxels, corners(voxels))):
        a = np.asarray(v) - (2 * c + W.OFFSETS) - REACH
        if (a < 0).any() or (a + 2 * REACH + 1 > 2 * SIDE).any():
            refuse("a ball leaves its cube")
        out[(k, *(slice(i, i + 2 * REACH + 1) for i in a))] = shape
    return out


def eight(x):
    return x.reshape(SIDE, 2, SIDE, 2, SIDE, 2).sum((1, 3, 5))


def brain_of(x):
    """Brain voxels: not 0, or 0 with all six neighbours not 0 (a value that the banks' 16-bit numbers rounded to 0)."""
    zero, lone = x == 0, np.zeros(x.shape, bool)
    i, a, b = slice(1, -1), slice(None, -2), slice(2, None)
    lone[i, i, i] = zero[i, i, i] & ~(zero[a, i, i] | zero[b, i, i] | zero[i, a, i] | zero[i, b, i] | zero[i, i, a] | zero[i, i, b])
    return ~zero | lone


def scaling(job):
    """For some scans: a and b of 2 mm = a x block mean of 1 mm + b, how well they rebuild the 2 mm scan, and the balls' mean over each block's brain voxels."""
    fine, coarse, rows, voxels = job
    ones, twos, balls, first, out = np.load(fine, mmap_mode="r"), np.load(coarse, mmap_mode="r"), balls_of(voxels), corners(voxels), []
    for r in rows:
        x, z = np.asarray(ones[r], dtype=np.float32), np.asarray(twos[r], dtype=np.float32)
        fine_brain = brain_of(x)
        blocks = lambda y: np.roll(y, tuple(-o for o in W.OFFSETS), axis=(0, 1, 2)).reshape(z.shape[0], 2, z.shape[1], 2, z.shape[2], 2).sum((1, 3, 5))
        count = blocks(fine_brain.astype(np.float32))
        mean, whole, brain = blocks(x) / np.maximum(count, 1), z != 0, count >= 4  # a lone 0 at 2 mm is nearly always a real hole of the mask (why355.py)
        a, b = np.polyfit(mean[brain].astype(np.float64), z[brain].astype(np.float64), 1)
        error, share = np.where(brain, np.abs(a * mean + b - z), 0), np.zeros((len(voxels),) + (SIDE,) * 3, np.float32)
        worst = 0.0
        for k, c in enumerate(first):
            s = 2 * c + W.OFFSETS
            inside = fine_brain[tuple(slice(i, i + 2 * SIDE) for i in s)]
            count = eight(inside.astype(np.float32))
            share[k] = np.where(count >= 4, eight(balls[k] * inside) / np.maximum(count, 1), 0)
            worst = max(worst, float(error[tuple(slice(i, i + SIDE) for i in c)][share[k] > 0].max(initial=0)))
        out.append((a, b, worst, float(np.sqrt((error[brain] ** 2).mean())), int((brain != whole).sum()), share))
    return out


def draw(out, adni, place_file, procs):
    voxels = json.loads(place_file.read_text())["voxels"]
    out.mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        jobs = []
        for s in SPLITS:
            ids = [np.load(adni / f"{b}/{s}_ids.npy", allow_pickle=True).astype(str) for b in ("bank_n4_192", "bank_n4_96")]
            if not np.array_equal(*ids):
                refuse("the two banks hold other people")
            jobs += [(str(adni / f"bank_n4_192/{s}_{view}.npy"), str(adni / f"bank_n4_96/{s}_{view}.npy"), c, voxels) for c in np.array_split(np.arange(len(ids[0])), procs * 2) if len(c)]
        with Pool(procs) as pool:
            got = [p for part in pool.imap(scaling, jobs) for p in part]
        a, b, worst, rms, mask, share = (np.array(x) for x in zip(*got))
        print(f"SCALING {view}: {len(a)} scans; a {a.min():.4f} to {a.max():.4f}, b {b.min():+.4f} to {b.max():+.4f}; the 2 mm scans rebuilt within {worst.max():.4f} at the spots (the worst voxel),"
              f" {rms.max():.4f} over the brain (root mean square, the worst scan); voxels that are brain in one only: {mask.sum()} in all", flush=True)
        if not worst.max() <= OFF or mask.sum() > FEW:
            refuse("the 2 mm scans are not the block means of the 1 mm scans")
        np.savez(out / f"draw_{view}.npz", a=a, b=b, share=share, voxels=voxels)
    print("DRAW DONE")


def people_of(adni):
    S.SEED = SEED  # the own part's draw
    n, volume, own, value = S.people_of(adni)
    ids = np.concatenate([np.load(adni / f"{b}/{s}_ids.npy", allow_pickle=True).astype(str) for b in ("bank_n4_96", "bank_n4_192") for s in SPLITS])
    if not np.array_equal(ids[: len(own)], ids[len(own) :]):
        refuse("the two banks hold other people")
    return n, volume, own, norm.cdf(value)


def full_amount(spot, view):
    return S.SIGN[view] * spot[view][1]


class Scans:
    """One view's 2 mm scans of all people, with and without spots."""

    def __init__(self, adni, spot, folder, view, amount):
        self.clean = np.concatenate([np.load(adni / f"bank_n4_96/{s}_{view}.npy") for s in SPLITS])
        with np.load(Path(folder) / f"draw_{view}.npz") as d:
            if d["voxels"].tolist() != spot["voxels"] or len(d["a"]) != len(self.clean):
                refuse("the balls' shares are of other places or people")
            self.share = d["share"]
            self.size = (full_amount(spot, view) * amount * d["a"])[:, None, None, None]
        self.cubes = [tuple(slice(i, i + SIDE) for i in c) for c in corners(spot["voxels"])]

    def planted(self, count, times=1.0):
        """The scans with the first `count` spots, in the bank's own type; and where the spots are. The gates: nothing else changed, and the spots are as strong as they should be."""
        change, spots = np.zeros(self.clean.shape, np.float32), np.zeros(self.clean.shape[1:], bool)
        for k, c in enumerate(self.cubes[:count]):
            change[(slice(None), *c)] += times * self.size * self.share[:, k]
            spots[c] |= (self.share[:, k] > 0).any(0)
        x = (self.clean + change).astype(self.clean.dtype)
        if not np.array_equal(x[:, ~spots], self.clean[:, ~spots]) or ((x != self.clean) & (change == 0)).any():
            refuse("GATE: a voxel outside the spots changed")
        if count and not np.abs(x[:, spots].astype(np.float64) - self.clean[:, spots] - change[:, spots]).max() <= OFF:
            refuse("GATE: a spot is not as strong as it should be")
        return x, spots, change

    def rescaled(self, change):
        """What the bank's last step would do to the whole scan if it ran again with the spots in: the shift and the scale, the largest over people."""
        shift, scale = [], []
        for z, d in zip(self.clean, change):
            old, new = z[z != 0].astype(np.float64), z[z != 0].astype(np.float64) + d[z != 0]
            shift.append(new.mean() - old.mean()), scale.append(new.std() / old.std())
        return float(np.abs(shift).max()), float(np.abs(np.array(scale) - 1).max())


# --- the reader --------------------------------------------------------------------------------------------------------


def kernels_of(x, cubes, n):
    """Stage 343's three looks: the mean cube, each cube, and here the whole brain."""
    look = [x[(slice(None), *c)].reshape(len(x), -1).astype(np.float64) for c in cubes]
    some = np.zeros(x.shape[1:], bool)
    for part in x:
        some |= part != 0
    return {"same": S.kernel_parts(np.mean(look, 0), n), "each": S.kernel_parts(np.hstack(look), n), "region": S.kernel_parts(x[:, some].astype(np.float32), n)}


def read(out, adni, place_file, folder):
    spot = json.loads(place_file.read_text())
    n, volume, own, amount = people_of(adni)
    y = own[n:]
    rows = np.vstack([np.arange(len(y)), np.random.default_rng(1).integers(len(y), size=(1000, len(y)))])
    result = {"spots": {k: spot[k] for k in ("voxels", "t1", "flair", "share")}, "people": [n, len(y)], "reads": {}, "rescaling": {}, "drawn": {}, "mL": {str(c): round(c * 0.26808, 2) for c in COUNTS}}
    for view in VIEWS:
        scans = Scans(adni, spot, folder, view, amount)
        for count in COUNTS:
            x, spots, change = scans.planted(count)
            p, mix, alpha = R.fit(kernels_of(x, scans.cubes[: count or MOST], n), volume, own, n)
            name = f"{view}; {count}"
            result["reads"][name] = {"r2": S.interval(S.r2(y, p, rows)), "mix": mix, "ridge": alpha}
            print(name, result["reads"][name], flush=True)
            if count:
                result["drawn"][name] = {"voxels_changed": int(spots.sum()), "largest_change": float(np.abs(change).max())}
            if count == MOST:
                result["rescaling"][view] = scans.rescaled(change)
                np.save(Path(folder) / f"cubes_{view}.npy", np.stack([x[(slice(None), *c)] for c in scans.cubes], 1))  # for the second program
        del scans, x, change
    a = np.column_stack([np.ones(len(own)), amount, volume])
    result["most"] = S.interval(S.r2(y, a[n:] @ np.linalg.lstsq(a[:n], own[:n], rcond=None)[0], rows))
    result["pass"] = passing(result)
    out.write_text(json.dumps(result, indent=1) + "\n")
    rule(result)


def passing(r):
    return [c for c in COUNTS[1:] if min(r["reads"][f"{v}; {c}"]["r2"][0] for v in VIEWS) >= BAR]


def rule(r):
    show = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    nothing = [r["reads"][f"{v}; 0"]["r2"][0] for v in VIEWS]
    print(f"\nRULES\nfull amount: T1 {-r['spots']['t1'][1]:+.3f}, FLAIR {r['spots']['flair'][1]:+.3f}\nnothing planted: T1 {nothing[0]:.3f}, FLAIR {nothing[1]:.3f}")
    if not max(nothing) <= NOTHING:
        return print("A GATE FAILS: NOTHING IS READ")
    print("the most a reader could get:", show(r["most"]))
    print("spots | mL | T1 | FLAIR | goes on")
    for c in COUNTS[1:]:
        print(f"{c} | {r['mL'][str(c)]:.1f} | " + " | ".join(show(r["reads"][f"{v}; {c}"]["r2"]) for v in VIEWS) + f" | {'yes' if c in r['pass'] else 'no'}")
    for v in VIEWS:
        print(f"{v}: scaling the scans again with 32 spots in would shift a whole scan by at most {r['rescaling'][v][0]:.4f} and stretch it by at most {r['rescaling'][v][1]:.2%}")
    print("GO ON: " + ", ".join(map(str, r["pass"])) + " spots" if r["pass"] else f"STOP: no number of spots reads {BAR:.2f} in both scans")


# --- the pilot's scans -------------------------------------------------------------------------------------------------


def bank(out, adni, place_file, folder, count, times, reads_file):
    """The 2 mm bank with the spots, for the trainer: the files of bank_n4_96 that a scan-only run reads."""
    spot = json.loads(place_file.read_text())
    n, volume, own, amount = people_of(adni)
    source, part = adni / "bank_n4_96", Path(f"{out}.part")
    sizes = [len(np.load(source / f"{s}_ids.npy", allow_pickle=True)) for s in SPLITS]
    part.mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        scans = Scans(adni, spot, folder, view, amount)
        x, spots, _ = scans.planted(count, times)
        for s, y in zip(SPLITS, np.split(x, np.cumsum(sizes)[:-1])):
            np.save(part / f"{s}_{view}.npy", y)
        back = np.concatenate([np.load(part / f"{s}_{view}.npy") for s in SPLITS])
        if not np.array_equal(back, x):
            refuse("the files are not the scans")
        got = float(S.r2(own[n:], R.fit(kernels_of(back, scans.cubes[:count], n), volume, own, n)[0], np.arange(len(own) - n)[None])[0])
        print(f"BANK {view}: {len(x)} scans, {count} spots at {times:g} x the contrast, {int(spots.sum())} voxels; the labelled reader gets {got:.4f}", flush=True)
        if times == 1:
            was = json.loads(reads_file.read_text())["reads"][f"{view}; {count}"]["r2"][0]
            if not abs(got - was) <= NEAR:
                refuse(f"the check read {was:.4f}")
        elif not got >= BAR:
            refuse("the labelled reader does not find the stronger spots")
    for s in SPLITS:
        np.save(part / f"{s}_ids.npy", np.load(source / f"{s}_ids.npy", allow_pickle=True))
    (part / "bank_meta.json").write_text(json.dumps({"made by": "stage 355, spots355.py bank", "from": "bank_n4_96", "spots": count, "times": times, "voxels": spot["voxels"][:count]}))
    os.replace(part, out)
    print("BANK DONE", flush=True)


# --- tests ---------------------------------------------------------------------------------------------------------------


def test():
    ball = S.ball(WIDTH, REACH)
    assert abs(ball.sum() - 268.08) < 0.5 and SIZES == (134, 536), ball.sum()
    for v in ([90, 101, 96], [91, 100, 97], [80, 80, 80]):  # every position within a 2 mm voxel; the cube holds the ball with 2 mm to spare, and the block means keep its volume
        b, c = balls_of([v])[0], corners([v])[0]
        assert abs(eight(b).sum() - ball.sum()) < 1e-3 and not np.concatenate([b[:2].ravel(), b[-2:].ravel(), b[:, :2].ravel(), b[:, -2:].ravel()]).any()
        middle = 2 * c + W.OFFSETS + np.array(nd.center_of_mass(b))
        assert np.allclose(middle, v, atol=1e-3), (middle, v)
    at, _ = fill(np.argwhere(np.ones((40, 40, 40))), np.random.default_rng(0))
    assert len(at) == MOST and all(((a - b) ** 2).sum() >= 100 for i, a in enumerate(at) for b in at[:i])
    few, tried = fill(np.argwhere(np.ones((12, 12, 12))), np.random.default_rng(0))
    assert len(few) < MOST and tried == ORDERS
    R.test()
    print("stage 355's tests pass")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("place", "draw", "read", "bank", "test"))
    p.add_argument("out", type=Path, nargs="?")
    for flag in ("--adni", "--small", "--place", "--draw", "--reads"):
        p.add_argument(flag, type=Path)
    p.add_argument("--procs", type=int, default=16)
    p.add_argument("--spots", type=int)
    p.add_argument("--times", type=float, default=1.0)
    a = p.parse_args()
    if a.what == "test":
        test()
    elif a.what == "place":
        place(a.out, a.adni, a.small, a.procs)
    elif a.what == "draw":
        draw(a.out, a.adni, a.place, a.procs)
    elif a.what == "read":
        read(a.out, a.adni, a.place, a.draw)
    else:
        bank(a.out, a.adni, a.place, a.draw, a.spots, a.times, a.reads)
