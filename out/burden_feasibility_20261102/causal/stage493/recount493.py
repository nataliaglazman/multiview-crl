"""Stage 493, part 1, counted again (RULES.md, gate 4). Written before any number of the stage existed.
  python recount493.py numbers O --adni A               three people's numbers made again with scipy, from the scans and the rules
  python recount493.py count O --adni A [--jobs J]      agreement, step and reading with stage 481's second program (recount481.py, as it is)
  python recount493.py compare O --adni A               differences and words, written again from the rules"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

import recount481 as C

SETS, SPLITS = ("A", "B", "C", "D", "E"), ("train", "val", "test")


def by_hand(x, brain, small, filters):
    """x: one 1 mm scan. The order of pairs493.SETS["D"]: averaged scan, wide and sharp; 1 mm scan, wide and sharp."""
    a, b, c = small
    y = np.pad(x.astype(np.float64), ((1, 0), (0, 0), (1, 0)))[:2 * a, :2 * b, :2 * c]   # the first block begins one voxel before the scan on the first and last axis
    mean = lambda q: sum(q[i::2, j::2, k::2] for i in (0, 1) for j in (0, 1) for k in (0, 1)) / 8
    mask = np.zeros(a * b * c, bool)
    mask[brain] = True
    mask = mask.reshape(small)
    keep = mask.copy()
    keep[1::2], keep[:, 1::2], keep[:, :, 1::2] = False, False, False
    near = {s: gaussian_filter(mask.astype(np.float64), s, mode="constant")[keep] for s in (2.5, 1.25)}
    say = lambda q, s: gaussian_filter(np.where(mask, q, 0), s, mode="constant")[keep] / near[s]
    v, old = np.where(mask, mean(y), 0), []
    for m, w in enumerate(filters):
        gap, blur = ((1, 0), (2, .7), (3, 1.4))[m // 4]
        wide = np.zeros((2 * gap + 1,) * 3)
        wide[::gap, ::gap, ::gap] = w
        old.append(np.abs(convolve(gaussian_filter(v, blur, mode="constant") if blur else v, wide, mode="constant")))
    old.append(v)
    big = np.repeat(np.repeat(np.repeat(mask, 2, 0), 2, 1), 2, 2)
    new = [mean(np.abs(convolve(np.where(big, y, 0), w.astype(np.float64), mode="constant"))) for w in filters[:4]]
    return np.concatenate([say(q, s) for maps, s in ((old, 2.5), (old, 1.25), (new, 2.5), (new, 1.25)) for q in maps])


def numbers(a):
    import check493 as N
    import pairs493 as T

    O, A, far = a.o, a.adni, {}
    n = len(np.load(A / "bank_n4_192/train_ids.npy", allow_pickle=True))
    rows = [0, n // 2, n - 1]
    q = np.load(O / "local/set_D.npz")
    for v, view in enumerate(N.VIEWS):
        scans = np.load(A / f"bank_n4_192/train_{view}.npy", mmap_mode="r")
        with np.load(O / "asked_D.npz") as d:
            f = {k: d[f"{k}_{v}"] for k in ("brain", "places", "filters", "average", "spread", "middle", "matrix")}
        mine = np.stack([by_hand(scans[r], f["brain"], tuple(int(i) for i in f["places"]), f["filters"]) for r in rows])
        theirs = N.some(A, v, T.SETS["D"], rows)
        far[f"numbers, {view}: largest gap over a number's spread"] = float((np.abs(mine - theirs) / f["spread"]).max())
        said = (np.clip((mine - f["average"]) / f["spread"], -5, 5) - f["middle"]) @ f["matrix"]
        k = said.shape[1]
        turn = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
        far[f"asked, {view}: largest gap over their mean spread"] = float(np.abs(said @ turn - q[view][rows]).max())
    good = max(far.values()) < .02
    (O / "recount_numbers.json").write_text(json.dumps(far | {"good": good}, indent=1))
    print("NUMBERS AGREE" if good else "NUMBERS DIFFER", far, flush=True)
    if not good:
        raise SystemExit(1)


def count(a):
    from joblib import Parallel, delayed

    import recount481 as twice

    O = a.o
    (O / "local/recount").mkdir(exist_ok=True)
    for n in SETS:
        with np.load(O / f"local/set_{n}.npz") as d:
            both = np.stack([d["t1"], d["flair"]])
        np.savez(O / f"local/recount/code_{n}.npz", code_train=both, code_val=both[:, :0], code_test=both[:, :0])
    people = C.shared(O)
    Parallel(n_jobs=a.jobs)(delayed(twice.one)(O, n, O / f"local/recount/code_{n}.npz", t, *people) for t in C.T[::-1] for n in SETS)
    print("RECOUNTED", len(SETS) * len(C.T), flush=True)


def said_of(d):
    """The words of RULES.md. d: {"DA": (value, low, high) or None, "DC": ...}"""
    one, two = "CAN'T TELL", "NOT SHOWN"
    if d["DA"]:
        v, lo, hi = d["DA"]
        one = "MORE" if v >= .015 and lo > 0 else "NOT MORE" if v < .015 and hi < .03 else one
    if d["DC"] and d["DC"][0] >= .005 and d["DC"][1] > 0:
        two = "ADDS"
    end = {"MORE": "TRAIN ONE COPY AT 1 MM" if two == "ADDS" else "THE FINER TASK NEEDS NO 1 MM SCANS", "NOT MORE": "A 1 MM COPY WOULD KNOW NO MORE"}.get(one, "CAN'T TELL")
    return {"1": one, "2": two, "what follows": end}


def compare(a):
    O = a.o
    first = json.loads((O / "check.json").read_text())
    x = {n: [dict(np.load(O / f"local/recount/{n}_{t}.npz")) for t in C.T] for n in SETS}
    far = max(abs(float(q[k][0]) - first["values"][f"{n}|{t}"][k]) for n, z in x.items() for t, q in zip(C.T, z) for k in ("agree", "read"))
    d, gap = {}, 0.0
    for i, j in (("D", "A"), ("D", "C"), ("B", "A"), ("C", "A")):
        goal = [max(p, q) for p, q in zip(x[i][0]["agree"], x[j][0]["agree"])]
        r = C.reach(goal, x[i]) - C.reach(goal, x[j])
        d[i + j] = None if np.isnan(r[0]) or np.isnan(r).sum() > .01 * len(r) else C.between(r[~np.isnan(r)])
        theirs = first["against"][f"{i} against {j}"]["read"]
        gap = max(gap, np.inf if (d[i + j] is None) != (theirs is None) else 0 if theirs is None else max(abs(p - q) for p, q in zip(d[i + j], theirs)))
    words = said_of(d)
    good = far <= .002 and gap <= .002 and words == first["words"] and json.loads((O / "recount_numbers.json").read_text())["good"]
    lines = [f"{k}: " + ("out of reach" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]") for k, v in d.items()] + [f"words: {words}", f"largest distance, one value {far:.1e}, differences {gap:.1e}", "RECOUNT AGREES" if good else f"RECOUNT DIFFERS: {first['words']}"]
    (O / "recount.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("numbers", "count", "compare"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    {"numbers": numbers, "count": count, "compare": compare}[a.what](a)
