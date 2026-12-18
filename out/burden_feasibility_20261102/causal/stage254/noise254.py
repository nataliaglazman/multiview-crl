"""Stage 254's noise check (rules in causal/stage254/NOTES.md, written 17 Dec before any code or ADNI result). Made-up
data only.

n = 1,014; three groups of four measures (two left, two right; sides correlated .5, as ADNI's two sides vary together).
y = .4 L + .2 G + noise: L is held by the measure's own side's box (stage 230's generator, signal .8, components' spread
falling as k^-1/4), G by the whole brain's first block alone (so X beats B a little, as ADNI's deep grey does).
Candidates: the left box, the right box and a noise box, each with its own three middle blocks; Y's three blocks are the
whole brain's later components, shared by the candidates.
  null (60):   every middle block and every later component is noise. m = max(.02, the 95th percentile over repeats of
               the largest P - X among the groups whose interval is above zero).
  plant (30):  y gains .245 M (worth about .03); each side's 16-parcel block holds its side's M. How often R254b reads "the middle scales
               add" (per group).
  silent (60): y is noise. The largest N - O among the groups whose interval is above zero, O being stage 235's reader
               (core235.reads_folds, one box per group): its 95th percentile replaces .02 in R254a if larger.

    python noise254.py run OUT_DIR [--jobs 8] [--null 60] [--plant 30] [--silent 60]   (one file per repeat; resumes)
    python noise254.py read OUT_DIR OUT.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage235"), str(HERE.parent / "stage212"), str(HERE.parent / "stage156")]

N, GROUPS, COLS, WIDTH = 1014, 3, 4, 64
LEFT = [c for c in range(GROUPS * COLS) if c % COLS < 2]
RIGHT = [c for c in range(GROUPS * COLS) if c % COLS >= 2]
OWN, WHOLE_PART, PLANT, SIGNAL, SIDES = 0.4, 0.2, 0.245, 0.8, 0.5
FLOOR, RESAMPLES = 0.02, 1000
WORLDS = {"null": 0, "plant": 1, "silent": 2}


def latents(rng):
    """(n, 12): each right column correlated SIDES with the left column of its pair."""
    z = rng.standard_normal((N, GROUPS * COLS))
    z[:, RIGHT] = SIDES * z[:, LEFT] + np.sqrt(1 - SIDES ** 2) * z[:, RIGHT]
    return z


def block(rng, lat=None):
    f = rng.standard_normal((N, WIDTH))
    if lat is not None:
        f += SIGNAL * lat @ rng.standard_normal((lat.shape[1], WIDTH))
    return f * np.arange(1, WIDTH + 1) ** -0.25


def one(world, seed):
    import core235 as K
    import core254 as C

    t0 = time.time()
    rng = np.random.default_rng([254, WORLDS[world], seed])
    own, brain, mid = latents(rng), latents(rng), latents(rng)
    y = rng.standard_normal((N, GROUPS * COLS))
    if world != "silent":
        y = y + OWN * own + WHOLE_PART * brain
    if world == "plant":
        y = y + PLANT * mid
    boxes = [block(rng, own[:, LEFT]), block(rng, own[:, RIGHT]), block(rng)]
    whole = block(rng, brain)
    held = [mid[:, LEFT], mid[:, RIGHT], None] if world == "plant" else [None] * 3
    middle = [[block(rng), block(rng, h), block(rng)] for h in held]
    later = [block(rng) for _ in range(3)]
    splits = K.outer_splits(N)
    t = K.standardized_cols(y)
    w = y.var(0)
    raw = [t[tr] for tr, _ in splits]
    centres = [r.mean(0) for r in raw]
    tt = [r - c for r, c in zip(raw, centres)]
    groups = {g: list(range(g * COLS, (g + 1) * COLS)) for g in range(GROUPS)}

    def back(p):
        for (_, te), c in zip(splits, centres):
            p[te] += c
        return p

    reads = [C.read_chain(b, None if world == "silent" else whole,
                          {} if world == "silent" else {"P": e, "Y": later}, tt, splits) for b, e in zip(boxes, middle)]
    preds, picks = {}, {}
    for arm in reads[0]:
        p, box = C.chosen([r[arm]["pred"] for r in reads], [r[arm]["inner"] for r in reads], splits)
        preds[arm] = back(p)
        picks[arm] = [[(int(b), *reads[b][arm]["picks"][f][c]) for c, b in enumerate(row)] for f, row in enumerate(box)]
    old = [K.reads_folds(b, tt, splits) for b in boxes]
    preds["O"] = np.zeros_like(t)
    weights = {g: [(r * 1.0)[:, ms].var(0) for r in raw] for g, ms in groups.items()}
    for g, ms in groups.items():
        p, _ = K.chosen([0, 1, 2], {i: o[0] for i, o in enumerate(old)}, {i: o[1] for i, o in enumerate(old)}, splits, ms,
                        weights[g])
        preds["O"][:, ms] = p[:, ms]
    preds["O"] = back(preds["O"])
    pairs = [("B", "O")] if world == "silent" else [("P", "X"), ("P", "Y"), ("Y", "X"), ("X", "B"), ("B", "O")]
    return {"world": world, "seed": seed, "seconds": time.time() - t0,
            "reads": {a: [C.group_read(t, p, ms, w[ms]) for ms in groups.values()] for a, p in preds.items()},
            "pairs": {f"{a}-{b}": [C.paired(t, preds[a], preds[b], ms, w[ms], [254, 9, seed], RESAMPLES)
                                   for ms in groups.values()] for a, b in pairs},
            "picks": picks}


def to_file(out, world, seed):
    path = Path(out) / f"{world}_{seed:03d}.json"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(one(world, seed)))
        tmp.rename(path)
    print(time.strftime("%H:%M"), path.name, flush=True)


def summary(folder):
    import core254 as C

    runs = {w: [json.loads(p.read_text()) for p in sorted(Path(folder).glob(f"{w}_*.json"))] for w in WORLDS}

    def largest(rs, pair):
        return np.array([max([d for d, lo, _ in r["pairs"][pair] if lo > 0 and d > 0], default=0.0) for r in rs])

    top = largest(runs["null"], "P-X")
    m = max(FLOOR, float(np.percentile(top, 95)))
    top_a = largest(runs["silent"], "B-O")
    out = {"n": N, "repeats": {w: len(r) for w, r in runs.items()}, "null_largest_P-X_p95": float(np.percentile(top, 95)),
           "m": m, "silent_largest_N-O_p95": float(np.percentile(top_a, 95)),
           "m_a": max(FLOOR, float(np.percentile(top_a, 95)))}
    for w, rs in runs.items():
        o = {"reads": {a: float(np.mean([r["reads"][a] for r in rs])) for a in rs[0]["reads"]}}
        for pair in rs[0]["pairs"]:
            v = np.array([r["pairs"][pair] for r in rs]).reshape(-1, 3)
            o[pair] = {"mean": float(v[:, 0].mean()), "sd": float(v[:, 0].std()),
                       "interval_width_median": float(np.median(v[:, 2] - v[:, 1]))}
        if w != "silent":
            calls = np.array([[C.r254b(a, b, m) for a, b in zip(r["pairs"]["P-X"], r["pairs"]["P-Y"])] for r in rs])
            o["R254b per group"] = {c: float((calls == c).mean()) for c in
                                    ("the middle scales add", "more of the brain, not scale", "no gain of m", "unresolved")}
            o["any group adds"] = float((calls == "the middle scales add").any(1).mean())
            o["every group no gain of m"] = float((calls == "no gain of m").all(1).mean())
        alpha = [x[3] for r in rs for a in r["picks"] for row in r["picks"][a] for x in row]
        o["share at alpha 100"] = float(np.mean(np.array(alpha) == 100.0))
        o["share kept scaling"] = float(np.mean([x[1] == "kept" for r in rs for a in r["picks"] for row in r["picks"][a]
                                                 for x in row]))
        out[w] = o
    back = out["plant"]["R254b per group"]["the middle scales add"] < 0.5 or \
        out["null"]["R254b per group"]["no gain of m"] < 0.5
    out["the rules go back to the user"] = bool(back)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("run", "read"))
    p.add_argument("folder")
    p.add_argument("out", nargs="?")
    p.add_argument("--jobs", type=int, default=8)
    for w, k in (("null", 60), ("plant", 30), ("silent", 60)):
        p.add_argument(f"--{w}", type=int, default=k)
    a = p.parse_args(argv)
    if a.what == "run":
        from joblib import Parallel, delayed

        Path(a.folder).mkdir(parents=True, exist_ok=True)
        # plant and null interleaved, so a partial run holds some of each
        jobs = sorted([(s / k, w, s) for w, k in (("null", a.null), ("plant", a.plant), ("silent", a.silent)) for s in range(k)])
        Parallel(n_jobs=a.jobs)(delayed(to_file)(a.folder, w, s) for _, w, s in jobs)
        print("DONE", flush=True)
        return
    s = summary(a.folder)
    if a.out:
        Path(a.out).write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
