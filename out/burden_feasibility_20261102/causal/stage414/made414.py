"""Stage 414: three new sets of simulated brains from stage 302's generator (rules: RULES.md). Processor only.

    python made414.py places                 the two other places, drawn from a fixed seed -> places.json (white-matter maps of stage 302's old people only)
    python made414.py same                   the builder with stage 302's own seed gives stage 302's scans again, byte for byte (12 people a split)
    python made414.py build SET WORKERS      set 1, 2 or 3 -> STORE/setSET
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path[:0] = [str(S.parent / "stage302"), str(S.parent / "stage283"), str(S.parent / "stage279"), str(D), str(D.parents[1])]
import spot302 as S2  # noqa: E402

B, STORE, OLD = S2.B, Path("/data/natalia/stage414"), D / "bank_causal_nofield_fixedpos_s302a"
SEEDS, SIZES = {1: 4141000, 2: 4142000, 3: 4143000}, {"train": 1121, "test": 1000}
RUN_ARGS = B.run_args                                  # bank.py's own
APART, ROOM = 10, 2                                    # voxels


def places():
    at = np.load(S.parent / "stage302/site/worst.npy", mmap_mode="r")[3]        # radius .06 (site/search.txt's fourth line): the worst of 3,400 people's distances to a voxel with room
    cells, taken, out = np.argwhere(np.asarray(at) <= ROOM), [np.array(S2.CENTRE), np.array(B.FIXED_CENTRE)], []
    rng = np.random.default_rng(414)
    for _ in range(2):
        free = cells[np.min([np.linalg.norm(cells - t, axis=1) for t in taken], 0) >= APART]
        out.append(free[rng.integers(len(free))].tolist())
        taken.append(np.array(out[-1]))
        print(len(cells), "voxels with room,", len(free), "of them far enough ->", out[-1])
    (S / "places.json").write_text(json.dumps({"1": list(S2.CENTRE), "2": out[0], "3": out[1]}) + "\n")


def chunk(job):
    """bank.py's chunk with stage 302's spot, for other people: only the seed of the people changes, the graph stays args.seed's."""
    root, split, start, stop, options, seed = job
    os.sched_setaffinity(0, range(os.cpu_count()))      # an import pins the workers to one core
    S2.configure(options["spot"])

    def run_args(*a, **k):
        args = RUN_ARGS(*a, **k)
        args.data_seed = seed
        return args
    B.run_args = run_args
    landed, place = [], S2.S.spot_load

    def spot_load(*a, **k):
        load, voxel = place(*a, **k)
        landed.append(tuple(int(q) for q in voxel))
        return load, voxel
    S2.S.spot_load = spot_load
    try:
        B.chunk((root, split, start, stop, options))
    finally:
        S2.S.spot_load = place
    return start, stop, landed[-(stop - start):]


def old_landed(split):
    """Where the spot sits in stage 302's people, from their white-matter maps."""
    with np.load(S.parent / f"stage302/site/white_{split}.npz") as z:
        white = z["white"]
    return np.array([S2.S.place(w, 2 / 63, .1, S2.RADIUS, S2.CENTRE)[1] for w in white])


def make(root, seed, centre, sizes, people=None, workers=6):
    import build279 as B279
    root.mkdir(parents=True, exist_ok=False)
    options = {**B279.options_for({}, None, 0.4), "sizes": sizes, "spot": {"gain": S2.RUNGS["a"], "radius": S2.RADIUS, "centre": list(centre), "no_room": "error"}}
    np.save(root / "causal_adj.npy", B.causal_scm(RUN_ARGS(0.4).seed)["adj"])
    jobs = []
    for split, n in sizes.items():
        B.arrays(str(root), split, n, options["t1_values"], "w+")
        k = people or n
        step = -(-k // workers)              # one job a worker: every job first draws 128 people for the fixed reference
        jobs += [(str(root), split, s, min(s + step, k), options, seed) for s in range(0, k, step)]
    with ProcessPoolExecutor(workers) as pool:
        done = [(j[1], r) for j, r in zip(jobs, pool.map(chunk, jobs))]
    landed = [v for _, r in done for v in r[2]]
    for split in sizes:
        mine = np.array([v for s, r in done if s == split for v in r[2]])
        assert people or len(mine) == sizes[split]
        np.save(root / f"{split}_landed.npy", mine)
    spots, count = np.unique(landed, axis=0, return_counts=True)
    size = shown(seed, centre).mean(0) if not people else []
    note = {"the spot itself, T1 and FLAIR": [float(q) for q in size], "seed": seed, "target": list(centre), "largest distance from the target, voxels": float(np.linalg.norm(spots - np.array(centre), axis=1).max()), "centres": {str(s.tolist()): int(c) for s, c in zip(spots, count)}}
    (root / "made.json").write_text(json.dumps(note, indent=1) + "\n")
    return note


def shown(seed, centre, people=100):
    """The spot itself: training people drawn with and without it; root of the summed squared difference, mean over people, per scan type."""
    import warnings
    import build279 as B279
    import torch
    torch.set_num_threads(1)
    S2.configure({"gain": S2.RUNGS["a"], "radius": S2.RADIUS, "centre": list(centre), "no_room": "error"})
    o = B279.options_for({}, None, 0.4)
    args = RUN_ARGS(0.4, o["radius"], o["sigma"], o["nuisance"], o["causal"])
    args.data_seed = seed
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = B.T.make_dataset(args, "train", SIZES["train"] if seed != 42 else 2000)
        ds._inner.scm = B.causal_scm(args.seed)
        B.set_field(ds._inner.renderer, o["field"]), B.set_gain(ds._inner.renderer, o["gain"]), B.set_position(ds._inner.renderer, o["position"])
        ds[0]
        state, out = ds._inner.renderer._spot283, []
        for i in range(people):
            on = ds[i]
            state["off"] = True
            off = ds[i]
            state["off"] = False
            out.append([float(((on["image"][v][0] - off["image"][v][0]).double() ** 2).sum() ** .5) for v in range(2)])
    return np.array(out)


def same():
    import shutil
    import tempfile
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=STORE) as d:
        root = Path(d) / "same"
        print(make(root, RUN_ARGS(0.4).data_seed, S2.CENTRE, {"train": 2000, "test": 1000}, 12, 2))
        for split in ("train", "test"):
            for f in ("t1_04", "flair", "zc", "vox", "cells"):
                a, b = (np.load(p / f"{split}_{f}.npy", mmap_mode="r")[:12] for p in (root, OLD))
                assert np.array_equal(a, b), (split, f)
        landed = np.load(root / "test_landed.npy")
        shutil.rmtree(root)
    old = old_landed("test")[:12]
    assert np.array_equal(landed, old), "the places are not the old ones"
    print(f"SAME: 24 people's scans and numbers byte for byte, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    STORE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "build":
        which, t0 = int(sys.argv[2]), time.time()
        centre = json.loads((S / "places.json").read_text())[sys.argv[2]]
        print(json.dumps(make(STORE / f"set{which}", SEEDS[which], centre, SIZES, workers=int(sys.argv[3]))), f"BUILT in {time.time() - t0:.0f} s")
    else:
        {"places": places, "same": same}[sys.argv[1]]()
