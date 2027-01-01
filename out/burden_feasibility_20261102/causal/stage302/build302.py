"""Stage 302's bank (rules in causal/stage302/NOTES.md): the main bank plus the linked spot at one gain.

bank.py's main-bank recipe (--causal --field off --lesion-position fixed, 2,000 / 400 / 1,000 subjects) with
spot302.py's spot. Stage 283's builder with spot302's configure in place of spot's; the record it writes
(bank302.json) holds the same measurements against the main bank. The residual channel is not made: E's network
reads the scan alone (--cut-residual), so no run of this stage loads it.

    python build302.py OUT_DIR --gain G [--workers N] [--limit K]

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
sys.path[:0] = [str(HERE), str(D / "causal" / "stage283"), str(D / "causal" / "stage279"), str(D), str(HERE.parents[3])]
import spot302 as S2  # noqa: E402
import build283 as B283  # noqa: E402  (differences against the main bank)

B, B279 = B283.B, B283.B279


def chunk(job):
    S2.configure(job[4]["spot"])
    return B.chunk(job)


def build(root, gain, workers=None, limit=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    spot = {"gain": float(gain), "radius": S2.RADIUS, "centre": list(S2.CENTRE)}
    options = {**B279.options_for({}, None, 0.4), "spot": spot}
    np.save(root / "causal_adj.npy", B.causal_scm(B279.RUN_ARGS(0.4).seed)["adj"])  # the main bank's graph, as stored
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
    meta = {"stage": 302, "recipe": "bank.py --causal --field off --lesion-position fixed, plus spot302.py",
            "spot": {**spot, "own_part_column": S2.DIM, "parent_column": S2.PARENT, "link": S2.LINK, "own": S2.OWN,
                     "name": S2.NAME, "value": "link * brain + own * column 3"},
            "graph": "the stored causal_adj.npy is the main bank's; this bank adds the edge brain -> spot",
            "factors": list(S2.FACTORS8.values()), "t1key": "t1_04", "sizes": list(B279.SIZES), "limit": limit,
            "residual_channel": False,
            "redrawn_against_main_bank": B279.redrawn(root, limit),
            "against_main_bank": B283.differences(root, limit)}
    (root / "bank302.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--gain", type=float, required=True)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    if not a.gain > 0:
        p.error("--gain must be positive")
    meta = build(a.root, a.gain, a.workers, a.limit)
    print(json.dumps(meta), flush=True)
    print("BANK DONE", flush=True)


if __name__ == "__main__":
    main()
