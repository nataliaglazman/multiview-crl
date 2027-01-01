"""Stage 398, described only: the bias left when the faint factor drives treatment and outcome, with the landscapes' codes turned up and as drawn. Stage 341's cost341.one, unchanged, at step 50,000.
    python bias398.py WORKERS      -> bias398.json"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path[:0] = [str(H.parent / "stage341"), str(H.parent / "stage332")]
import cost341 as K  # noqa: E402
import numpy as np  # noqa: E402

STEP = 50000


def codes(folder):
    d = np.load(folder / "run.npz")
    at = d["steps"].tolist().index(STEP)
    return {STEP: {(seed, look): d["codes"][at, i, l].astype(float) for i, seed in enumerate(range(1, 11)) for l, look in enumerate(K.LOOKS)}}


if __name__ == "__main__":
    out, t = {}, time.time()
    with mp.get_context("spawn").Pool(int(sys.argv[1]), initializer=K.begin) as p:
        K.begin()
        full = codes(K.R.RUNS / "match_full")
        for name in ("disc02", "stripes02", "disc05", "stripes05"):
            for kind, folder in (("as drawn", K.R.RUNS / f"match_{name}"), ("turned up", Path("/data/natalia/stage398/landscapes") / name)):
                x = out[f"{name}, {kind}"] = K.one(p, full, codes(folder), K.S.FACTORS.index(name[:-2]), range(100), (STEP,))
                print(f"{time.time() - t:.0f} s", "\n".join(K.lines(f"{name}, {kind} (called 'missing' below; 'holding' = full strength)", x)), flush=True)
                (H / "bias398.json").write_text(json.dumps(out, indent=1) + "\n")
    print("BIAS DONE")
