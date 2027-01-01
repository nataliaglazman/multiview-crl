"""Stage 418, described (rules: RULES_R.md): random filters in place of local detail's edges and blobs, on the 253 real measures. Uses local418.py's reader as it is. Processor only.
  python random418.py sets|reads|bias|result O --adni A --old FOLDER_OF_RULES_LOCAL [--jobs J]"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

import layers409 as L
import levels_real418 as J
import local418 as D
import look418 as K
import read384 as Q

KINDS = {"r1": (1, True), "r2": (2, True), "n1": (1, False)}   # seed of the filters, sign dropped
SPACING = ((1, None), (2, .7), (3, 1.4))   # voxels between a filter's weights, blur before it; 4 filters each
SETS = {**{f"{b}{k}N": [f"{b}{k}N"] for b in KINDS for k in (512, 128)}, **{f"c{s}+{b}128N": [f"c{s}", f"{b}128N"] for b in KINDS for s in D.SEEDS}}
OLD = {"c": [["c42"], ["c1"], ["c2"]], "t512N": [["t512N"]], "t128N": [["t128N"]], "c+t128N": [[f"c{s}", "t128N"] for s in D.SEEDS], "c+as128N": [[f"c{s}", "as128N"] for s in D.SEEDS], "w": [[f"w{s}"] for s in D.SEEDS]}
ARMS = {**OLD, **{f"{b}{k}N": [[f"{b}{k}N"]] for b in KINDS for k in (512, 128)}, **{f"c+{b}128N": [[f"c{s}", f"{b}128N"] for s in D.SEEDS] for b in KINDS}}
D.SETS |= SETS


def filters(seed):
    """(4 filters x 3 spacings, 3, 3, 3): normal numbers, mean taken out, length 1; the same for T1 and FLAIR."""
    f = np.random.default_rng(seed).normal(size=(12, 3, 3, 3))
    f -= f.mean((1, 2, 3), keepdims=True)
    return (f / np.sqrt((f ** 2).sum((1, 2, 3), keepdims=True))).astype(np.float32)


def spaced(f, step):
    out = np.zeros((2 * step + 1,) * 3, np.float32)
    out[::step, ::step, ::step] = f
    return out


def maps(at, x, shape, kinds):
    """local418.seven with 12 random filters in place of its six detail maps; kind -> the numbers of one scan type, the maps side by side."""
    brain, _, _ = K.spreads(x)
    mask, grid = np.zeros(shape, bool), np.zeros(shape, bool)
    mask.ravel()[at[brain]] = True
    grid[::2, ::2, ::2] = True
    norm, keep = gaussian_filter(mask.astype(np.float32), D.NEAR, mode="constant"), mask & grid
    out = {k: np.zeros((13, len(x), int(keep.sum())), np.float32) for k in kinds}
    near = lambda y: gaussian_filter(np.where(mask, y, 0), D.NEAR, mode="constant")[keep] / norm[keep]
    f = {seed: filters(seed) for seed, _ in kinds.values()}

    def one(i):
        v = np.zeros(shape, np.float32)
        v[mask] = x[i, brain]
        before = [v if s is None else gaussian_filter(v, s, mode="constant") for _, s in SPACING]
        for k in kinds:
            out[k][12, i] = near(v)
        for seed, w in f.items():
            for m in range(12):
                y = convolve(before[m // 4], spaced(w[m], SPACING[m // 4][0]), mode="constant")
                for k, (s, drop) in kinds.items():
                    if s == seed:
                        out[k][m, i] = near(np.abs(y) if drop else y)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, range(len(x))))
    return {k: D.side(v) for k, v in out.items()}


def sets(a):
    O, A = a.o, a.adni
    if not (a.old / "logs/result.done").exists():
        raise SystemExit("the job of RULES_LOCAL.md has not ended well")
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(exist_ok=True)
        for f in (a.old / folder).iterdir():
            if f.is_file() and f.name != "new_people.npz" and not (O / folder / f.name).exists():
                (O / folder / f.name).symlink_to(f.resolve())
    p, x = Q.people_of(O, "all"), J.scans(A, "bank_n4_96")
    K.N_FIT = L.N
    shape, vox = x[0].shape[1:], K.flat(x)
    del x
    got = {k: [] for k in KINDS}
    for at, y in vox:
        m = maps(at, y, shape, KINDS)
        for k in KINDS:
            got[k].append(D.numbers(m.pop(k)))
        L.say("filters done for one scan type")
    for k, both in got.items():
        for n in (512, 128):
            J.save(O, f"{k}{n}N", L.turned([y[:, :n] for y in both]), p)
    print("SETS", len(SETS), flush=True)


def one(O, name, how, what):
    import random418   # noqa: F401  the sets' names

    {"read": D.read_one, "lesion": D.lesion_one}[what](O, name, how)


def left(O, name):
    import random418   # noqa: F401

    D.bias_one(O, name)


def reads(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(one)(a.o, n, h, w) for w in ("read", "lesion") for n in SETS for h in D.HOWS)
    print("READS", 6 * len(SETS), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(left)(a.o, n) for n in SETS)
    print("BIAS", len(SETS), flush=True)


def result(a):
    import all371 as X
    import read406 as V

    O, main = a.o, X.weights(X.COUNTS)
    faint = np.isin(X.NAMES, json.loads((Path(__file__).resolve().parent / "groups419.json").read_text())["groups"]["faint"])
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, faint / faint.sum(), ten], "lesion load, T1": np.r_[lesion, zero, ten]}
    r = {(n, h): np.mean([1 - np.load(O / f"reads/{'+'.join(b)}_{h}.npy") for b in runs], 0) for n, runs in ARMS.items() for h in D.HOWS}
    lost = {n: {k: np.mean([dict(np.load(O / f"bias/{'+'.join(b)}_0_side.npz"))[k] for b in runs], 0) for k in ("usual", "bias")} for n, runs in ARMS.items()}
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines, out = ["c: contrastive, w: small matches (means of 3 runs); t: local detail; as: plain patterns; r1, r2: random filters, two draws, sign dropped; n1: r1's filters with the sign", "set | bias usual, gentler | " + " | ".join(f"{c} (T1, FLAIR, both)" for c in columns)], {}
    for n in ARMS:
        out[n] = {"bias": {k: float(v[0] @ main) for k, v in lost[n].items()}, **{c: [float(r[n, h][0] @ w) for h in D.HOWS] for c, w in columns.items()}}
        lines.append(f"{n} | {out[n]['bias']['usual']:.3f}, {out[n]['bias']['bias']:.3f} | " + " | ".join(", ".join(f"{q:.3f}" for q in out[n][c]) for c in columns))
    lines.append("both scans; above 0: the first is better")
    for x, y in (*((f"c+{b}128N", o) for b in KINDS for o in ("c", "c+as128N", "c+t128N")), *((f"{b}512N", o) for b in KINDS for o in ("c", "t512N")), ("c+r1128N", "c+n1128N"), ("r1512N", "n1512N")):
        d = r[x, "side"] - r[y, "side"]
        v = {**{c: V.ends(d @ w) for c, w in columns.items()}, "less bias by": V.ends((lost[y]["usual"] - lost[x]["usual"]) @ main), "gentler": V.ends((lost[y]["bias"] - lost[x]["bias"]) @ main)}
        out[f"{x} against {y}"] = v
        lines.append(f"{x} against {y}: " + "; ".join(f"{c} {f3(q)}" for c, q in v.items()))
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--old", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    K.free()
    import random418

    getattr(random418, a.what)(a)
