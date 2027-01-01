"""Stage 335's scans (rules in NOTES.md): stage 326's scans at 40% with six features hidden, that is drawn at one level in everyone: the average, and
for the ventricles one SD below it (at the average the smallest brains have no room for the lesion). The people, their stored true values, the graph,
the spot and every random draw are stage 326's (build326.py); so is the reference that sets the scans' grey levels.
Where a lesion does not fit, the generator draws the person again, and it fits more easily into averaged anatomy. So each person is first tried with
the full anatomy, as in stage 326, and only then drawn with the features hidden (the drawing uses no random numbers of its own).

    python build335.py OUT_DIR [--workers N] [--limit K] [--show-all]

--limit K renders only the first K people of each split (a test; the arrays keep their full size). --show-all hides nothing: the scans must then
be stage 326's, bit for bit (test335.py)."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage326"), str(HERE)]
import build326 as B326  # noqa: E402
from levels335 import HIDDEN  # noqa: E402

B, S2, B279 = B326.B, B326.S2, B326.B279


def configure(options):
    B279.configure(options["amps"])
    S2.configure(options["spot"])
    before, levels = B.set_position, list(options["hidden"].values())

    def set_position(renderer, position):
        before(renderer, position)
        real = renderer.render_structure

        def structure(z_content, *a, **k):
            if levels and not renderer._spot283["off"]:  # off: the drawing that sets the grey levels, left as it was
                real(z_content, *a, **k)  # refuses the people that stage 326's build refused
                z_content = z_content.clone()
                for column, level in levels:
                    z_content[column] = level
            return real(z_content, *a, **k)

        renderer.render_structure = structure

    B.set_position = set_position


def chunk(job):
    configure(job[4])
    return B.chunk(job)


def build(root, workers, limit=None, hidden=HIDDEN):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    spot = {"gain": S2.RUNGS["a"], "radius": S2.RADIUS, "centre": list(S2.CENTRE)}
    options = {**B279.options_for({"sulcal": 0.4}, None, 0.4), "spot": spot, "hidden": dict(hidden)}
    np.save(root / "causal_adj.npy", B.causal_scm(B279.RUN_ARGS(0.4).seed)["adj"])
    jobs = []
    for split, n in options["sizes"].items():
        B.arrays(str(root), split, n, options["t1_values"], "w+")
        k = n if limit is None else min(limit, n)
        step = max(1, k // (workers * 3))
        jobs += [(str(root), split, s, min(s + step, k), options) for s in range(0, k, step)]
    with ProcessPoolExecutor(workers) as pool:
        for done in pool.map(chunk, jobs):
            print("done", done, flush=True)
    meta = {"stage": 335, "recipe": "build326.py at 40%, with the hidden features' columns set to one level before the anatomy is drawn", "hidden": dict(hidden),
            "amps": options["amps"], "amp_scale": B279.amp_scale(options["amps"]),
            "spot": {**spot, "own_part_column": S2.DIM, "parent_column": S2.PARENT, "link": S2.LINK, "own": S2.OWN, "name": S2.NAME, "value": "link * brain + own * column 3"},
            "graph": "the stored causal_adj.npy is the main bank's; this bank adds the edge brain -> spot. The stored true values keep the hidden features",
            "factors": list(S2.FACTORS8.values()), "t1key": "t1_04", "sizes": list(B279.SIZES), "limit": limit, "residual_channel": False}
    (root / "bank335.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--show-all", action="store_true")
    a = p.parse_args()
    print(json.dumps(build(a.root, a.workers, a.limit, {} if a.show_all else HIDDEN)), flush=True)
    print("BANK DONE", flush=True)
