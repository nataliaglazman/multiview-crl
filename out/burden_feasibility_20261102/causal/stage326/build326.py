"""Stage 326's scans (rules in causal/stage326/NOTES.md): the main bank with two changes at once, stage 302's linked spot at
rung A (spot302.py, gain 0.40) and sulcal width at a fraction of its strength (stage 279's builder: --amp sulcal=DOSE, as
stage 295's banks). Every latent, the graph and every random draw are the main bank's. The residual channel is not made:
E's network reads the scan alone.

    python build326.py OUT_DIR --dose 0.4 [--workers N] [--limit K]

--limit K renders only the first K subjects of each split (for a test; the arrays keep their full size).
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "stage302"), str(HERE.parent / "stage283"), str(HERE.parent / "stage279"), str(D), str(HERE.parents[3])]
import spot302 as S2  # noqa: E402
import build279 as B279  # noqa: E402

B = S2.B


def chunk(job):
    B279.configure(job[4]["amps"])
    S2.configure(job[4]["spot"])
    return B.chunk(job)


def build(root, dose, workers, limit=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    spot = {"gain": S2.RUNGS["a"], "radius": S2.RADIUS, "centre": list(S2.CENTRE)}
    options = {**B279.options_for({"sulcal": dose}, None, 0.4), "spot": spot}
    np.save(root / "causal_adj.npy", B.causal_scm(B279.RUN_ARGS(0.4).seed)["adj"])  # the main bank's graph, as stored
    jobs = []
    for split, n in options["sizes"].items():
        B.arrays(str(root), split, n, options["t1_values"], "w+")
        k = n if limit is None else min(limit, n)
        step = max(1, k // (workers * 3))
        jobs += [(str(root), split, s, min(s + step, k), options) for s in range(0, k, step)]
    with ProcessPoolExecutor(workers) as pool:
        for done in pool.map(chunk, jobs):
            print("done", done, flush=True)
    meta = {"stage": 326, "recipe": "bank.py --causal --field off --lesion-position fixed, plus spot302.py and build279.py's amplitude",
            "amps": options["amps"], "amp_scale": B279.amp_scale(options["amps"]),
            "spot": {**spot, "own_part_column": S2.DIM, "parent_column": S2.PARENT, "link": S2.LINK, "own": S2.OWN, "name": S2.NAME,
                     "value": "link * brain + own * column 3"},
            "graph": "the stored causal_adj.npy is the main bank's; this bank adds the edge brain -> spot",
            "factors": list(S2.FACTORS8.values()), "t1key": "t1_04", "sizes": list(B279.SIZES), "limit": limit,
            "residual_channel": False, "redrawn_against_main_bank": B279.redrawn(root, limit)}
    (root / "bank326.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--dose", type=float, required=True, choices=(0.4, 0.2, 0.1))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    print(json.dumps(build(a.root, a.dose, a.workers, a.limit)), flush=True)
    print("BANK DONE", flush=True)


if __name__ == "__main__":
    main()
