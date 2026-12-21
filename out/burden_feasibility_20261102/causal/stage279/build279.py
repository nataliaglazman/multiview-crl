"""Stage 279's synthetic banks (rules in causal/stage279/NOTES.md).

bank.py's main-bank recipe (--causal --field off --lesion-position fixed, 2,000 / 400 / 1,000 subjects), changed only
in how strongly the renderer draws some factors:
  --amp NAME=SCALE   that factor's amplitude times SCALE, through the generator's own synthetic_content_amp_scale
  --radius R         the lesion's full radius (the main bank: 0.1)
  --t1-value V       the lesion's T1 value (the main bank: 0.4, stored as t1_04; 0.0 is stored as t1_00)
The latents, the graph and every random draw are the main bank's. A subject differs in its latents only if the
generator redraws it because its lesion no longer fits; the builder counts those against the main bank's stored latents.

    python build279.py OUT_DIR [--amp NAME=SCALE ...] [--radius R] [--t1-value V] [--workers N] [--limit K]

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
sys.path[:0] = [str(D), str(HERE.parents[3])]  # bank.py; the repository root, for training.*
import bank as B  # noqa: E402

RUN_ARGS = B.run_args  # bank.py's own, kept so configure() never wraps twice
MAIN = D / "bank_causal_nofield_fixedpos"
SIZES = (2000, 400, 1000)
FACTORS = {name: dim for dim, name in B.CAUSAL_FACTORS.items()}


def amp_scale(amps):
    """The generator's per-factor amplitude list: each named factor's scale, 1 elsewhere."""
    scale = [1.0] * 9
    for name, value in amps.items():
        scale[FACTORS[name]] = float(value)
    return scale


def configure(amps):
    """Point bank.py's run_args at this bank's amplitudes (idempotent, from bank.py's original)."""

    def run_args(t1_value, radius=None, sigma=None, nuisance=False, causal=False):
        args = RUN_ARGS(t1_value, radius, sigma, nuisance, causal)
        if any(float(v) != 1.0 for v in amps.values()):
            args.synthetic_content_amp_scale = amp_scale(amps)
        return args

    B.run_args = run_args


def chunk(job):
    configure(job[4]["amps"])
    return B.chunk(job)


def options_for(amps, radius, t1_value):
    return {"sizes": dict(zip(B.SPLITS, SIZES)), "t1_values": [float(t1_value)], "radius": radius, "sigma": None,
            "nuisance": False, "causal": True, "field": "off", "gain": "on", "position": "fixed",
            "amps": {name: float(value) for name, value in amps.items()}}


def redrawn(root, limit=None):
    """Per split, how many subjects' latents differ from the main bank's stored ones (the generator redrew them)."""
    counts = {}
    for split, n in zip(B.SPLITS, SIZES):
        k = n if limit is None else min(limit, n)
        new = np.load(f"{root}/{split}_zc.npy", mmap_mode="r")[:k]
        old = np.load(MAIN / f"{split}_zc.npy", mmap_mode="r")[:k]
        counts[split] = [int((np.abs(new - old).max(1) > 0).sum()), k]
    return counts


def build(root, amps=None, radius=None, t1_value=0.4, workers=None, limit=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    options = options_for(amps or {}, radius, t1_value)
    np.save(root / "causal_adj.npy", B.causal_scm(RUN_ARGS(t1_value).seed)["adj"])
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
    meta = {"stage": 279, "recipe": "bank.py --causal --field off --lesion-position fixed", "amps": options["amps"],
            "amp_scale": amp_scale(options["amps"]), "radius": radius, "t1_value": float(t1_value),
            "t1key": B.T1_KEYS[float(t1_value)], "sizes": list(SIZES), "limit": limit,
            "redrawn_against_main_bank": redrawn(root, limit)}
    (root / "bank279.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def parse_amps(pairs, error):
    amps = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        if name not in FACTORS or not value:
            error(f"--amp takes NAME=SCALE with NAME one of {', '.join(FACTORS)}; got {pair}")
        amps[name] = float(value)
        if not amps[name] > 0:
            error("--amp scales must be positive")
    return amps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--amp", nargs="*", default=[], metavar="NAME=SCALE")
    p.add_argument("--radius", type=float, default=None)
    p.add_argument("--t1-value", type=float, default=0.4, choices=sorted(B.T1_KEYS))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    meta = build(a.root, parse_amps(a.amp, p.error), a.radius, a.t1_value, a.workers, a.limit)
    print(json.dumps(meta), flush=True)
    print("BANK DONE", flush=True)


if __name__ == "__main__":
    main()
