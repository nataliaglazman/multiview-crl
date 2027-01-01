"""Stage 437, inside its one job, no graphics card (rules: causal/stage437/NOTES.md): the 8 mm layer and the codes of the three tuned contrastive networks (stage 404's final runs, step 20,000), by stage 432's program.

  python export437.py --adni A --out O --jobs J [--steps 20000]
O/n{seed}.npz: p8 (2 scans, people, 8,192), code (512). Check E1: the network's file names that step, the people are stage 384's in their order, and the saved codes of stage 404 come back within .01 of a number's
spread (the saved ones are then kept). Rows of people stay on the cluster.
"""
import argparse
from pathlib import Path

import export432 as E
import numpy as np

RUN = "adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{}"
theirs = E.weights


def weights(A, kind, seed, steps, edge):
    return theirs(A / "stage404" if kind == "n" else A, kind, seed, steps, edge)  # stage 404 keeps its runs in its own folder


def one(A, O, seed, steps):
    E.RUNS["n"], E.SAVED["n"], E.weights = (RUN, 1), "stage404", weights
    return E.one(A, O, "n", seed, steps)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    import export437 as me

    q = argparse.ArgumentParser()
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=3)
    q.add_argument("--steps", type=int, default=20000)
    a = q.parse_args()
    if not (a.out / "ids.npy").exists():
        np.save(a.out / "ids.npy", np.load(a.adni / "stage384/ids.npy").astype(str))
    for line in Parallel(n_jobs=a.jobs)(delayed(me.one)(a.adni, a.out, s, a.steps) for s in E.SEEDS):
        print(line, flush=True)
    print("EXPORT COMPLETE", flush=True)
