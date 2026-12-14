"""Stage 194's synthetic banks (rules in causal/stage194/NOTES.md, written 12 Dec 22:11 before any code or result).

bank.py's main-bank recipe (--causal --field off --lesion-position fixed --t1-values 0.4), changed in at most two ways:
  --amp A       the temporal (z_content[6]) and thickness (z_content[5]) amplitudes times A, through the generator's
                own synthetic_content_amp_scale; every other factor unchanged
  --nuisance K  the generator's two nuisance fields (gyral deformation, fissure wiggle) on, at K times their strength
                (z_deformation and z_fissure times K); the factors keep the main bank's tanh squash
No random draw changes: a subject differs only if the generator redraws it because its lesion no longer fits.

    python build194.py OUT_DIR [--amp A] [--nuisance K] [--sizes 2000 16 1000]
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

RUN_ARGS, SET_POSITION = B.run_args, B.set_position  # bank.py's own, kept so configure() never wraps twice
TEMPORAL, THICKNESS = 6, 5


def amp_scale(amp):
    """The generator's per-factor amplitude list: A on temporal and thickness, 1 elsewhere."""
    scale = [1.0] * 9
    scale[TEMPORAL] = scale[THICKNESS] = float(amp)
    return scale


def configure(amp, nuisance):
    """Point bank.py's run_args and set_position at this arm's settings (idempotent, from bank.py's originals)."""

    def run_args(t1_value, radius=None, sigma=None, nuisance_flag=False, causal=False):
        args = RUN_ARGS(t1_value, radius, sigma, nuisance_flag, causal)
        if amp != 1.0:
            args.synthetic_content_amp_scale = amp_scale(amp)
        if nuisance > 0:
            args.synthetic_clean_content = False
        return args

    def set_position(renderer, position):
        SET_POSITION(renderer, position)
        if nuisance > 0:
            renderer.content_squash = "tanh"
            if nuisance != 1.0:
                inner = renderer.render_structure

                def render_structure(z_content, z_deformation, z_fissure, *a, **k):
                    return inner(z_content, z_deformation * nuisance, z_fissure * nuisance, *a, **k)

                renderer.render_structure = render_structure

    B.run_args, B.set_position = run_args, set_position


def chunk(job):
    options = job[4]
    configure(options["amp"], options["nuisance_k"])
    return B.chunk(job)


def options_for(amp, nuisance, sizes):
    return {"sizes": dict(zip(B.SPLITS, sizes)), "t1_values": [0.4], "radius": None, "sigma": None,
            "nuisance": False, "causal": True, "field": "off", "gain": "on", "position": "fixed",
            "amp": float(amp), "nuisance_k": float(nuisance)}


def build(root, amp=1.0, nuisance=0.0, sizes=(2000, 16, 1000), workers=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    options = options_for(amp, nuisance, sizes)
    np.save(root / "causal_adj.npy", B.causal_scm(RUN_ARGS(0.4).seed)["adj"])
    jobs = []
    workers = workers or B.WORKERS
    for split, n in options["sizes"].items():
        B.arrays(str(root), split, n, options["t1_values"], "w+")
        step = max(1, n // (workers * 2))
        jobs += [(str(root), split, s, min(s + step, n), options) for s in range(0, n, step)]
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(chunk, jobs):
            pass
    meta = {"stage": 194, "recipe": "bank.py --causal --field off --lesion-position fixed --t1-values 0.4",
            "amp": float(amp), "amp_scale": amp_scale(amp), "nuisance": float(nuisance), "sizes": list(sizes)}
    (root / "bank194.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--amp", type=float, default=1.0)
    p.add_argument("--nuisance", type=float, default=0.0)
    p.add_argument("--sizes", type=int, nargs=3, default=[2000, 16, 1000], metavar=("TRAIN", "VAL", "TEST"))
    a = p.parse_args()
    if not (a.amp >= 0 and a.nuisance >= 0):
        p.error("--amp and --nuisance must be nonnegative")
    print(json.dumps(build(a.root, a.amp, a.nuisance, a.sizes)), flush=True)
    print("BANK DONE", flush=True)


if __name__ == "__main__":
    main()
