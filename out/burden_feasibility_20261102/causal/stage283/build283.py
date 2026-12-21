"""Stage 283's synthetic banks (rules in causal/stage283/NOTES.md): the main bank plus a second soft spot.

bank.py's main-bank recipe (--causal --field off --lesion-position fixed, 2,000 / 400 / 1,000 subjects) with spot.py's
second lesion drawn from latent column 3. The anatomy, the lesion, the latents, the graph and every random draw are
the main bank's, so no subject can be redrawn; the builder still counts latents that differ, and it measures what
else differs: nothing but voxels around the spot may.

    python build283.py OUT_DIR --gain G [--radius 0.09] [--workers N] [--limit K]

--limit K renders only the first K subjects of each split (for the tests; the arrays keep their full size).
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE), str(D / "causal" / "stage279"), str(D), str(HERE.parents[3])]
import bank as B  # noqa: E402
import build279 as B279  # noqa: E402  (options, sizes, the redraw count)
import spot as S  # noqa: E402

MAIN = B279.MAIN
RECORDS = ("zc", "vox", "cells")  # the latents and the lesion's own records: the main bank's, exactly
VIEWS = ("t1_04", "flair")


def chunk(job):
    S.configure(job[4]["spot"])
    return B.chunk(job)


def differences(root, limit=None):
    """What differs from the main bank, per split: the records (must be none) and, per view, the voxels that changed:
    the most in one subject, the farthest a changed voxel lies from its subject's changed voxels' centre (in voxels),
    and how many subjects did not change at all."""
    out = {}
    for split, n in zip(B.SPLITS, B279.SIZES):
        k = n if limit is None else min(limit, n)
        cell = {"subjects": k, "records_differ": [key for key in RECORDS if not np.array_equal(
            np.load(f"{root}/{split}_{key}.npy", mmap_mode="r")[:k], np.load(MAIN / f"{split}_{key}.npy", mmap_mode="r")[:k])]}
        for key in VIEWS:
            new = np.load(f"{root}/{split}_{key}.npy", mmap_mode="r")
            old = np.load(MAIN / f"{split}_{key}.npy", mmap_mode="r")
            most, farthest, unchanged, largest = 0, 0.0, 0, 0.0
            for i in range(k):
                a, b = np.asarray(new[i], dtype=np.float32), np.asarray(old[i], dtype=np.float32)
                where = np.argwhere(a != b)
                if not len(where):
                    unchanged += 1
                    continue
                most = max(most, len(where))
                farthest = max(farthest, float(np.linalg.norm(where - where.mean(0), axis=1).max()))
                largest = max(largest, float(np.abs(a - b).max()))
            cell[key] = {"most_changed_voxels": most, "farthest_from_centre": farthest, "unchanged_subjects": unchanged,
                         "largest_change": largest}
        out[split] = cell
    return out


def build(root, gain, radius=0.09, workers=None, limit=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    spot = {"gain": float(gain), "radius": float(radius)}
    options = {**B279.options_for({}, None, 0.4), "spot": spot}
    np.save(root / "causal_adj.npy", B.causal_scm(B279.RUN_ARGS(0.4).seed)["adj"])
    jobs = []
    workers = workers or B.WORKERS
    for split, n in options["sizes"].items():
        B.arrays(str(root), split, n, options["t1_values"], "w+")
        k = n if limit is None else min(limit, n)
        step = max(1, k // (workers * 2))
        jobs += [(str(root), split, s, min(s + step, k), options) for s in range(0, k, step)]
    with ProcessPoolExecutor(workers) as pool:
        for done in pool.map(chunk, jobs):
            print("done", done, flush=True)
    meta = {"stage": 283, "recipe": "bank.py --causal --field off --lesion-position fixed, plus spot.py",
            "spot": {**spot, "latent_column": S.DIM, "name": S.NAME, "centre": list(S.CENTRE)},
            "factors": list(S.FACTORS8.values()), "t1key": "t1_04", "sizes": list(B279.SIZES), "limit": limit,
            "redrawn_against_main_bank": B279.redrawn(root, limit), "against_main_bank": differences(root, limit)}
    (root / "bank283.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--gain", type=float, required=True)
    p.add_argument("--radius", type=float, default=0.09)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    if not a.gain > 0 or not 0 < a.radius <= 0.1:
        p.error("--gain must be positive and --radius in (0, 0.1]")
    meta = build(a.root, a.gain, a.radius, a.workers, a.limit)
    print(json.dumps(meta), flush=True)
    print("BANK DONE", flush=True)


if __name__ == "__main__":
    main()
