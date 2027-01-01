"""Stage 406's rehearsal of the CPU jobs on stage 384's 430 made-up people (world384r.py). No real data.
   python world406r.py make CHECKOUT       adni/stage406 as the GPU job leaves it, and stage 371's readings of the nine codes it is checked against
   python world406r.py driver SCRIPT ARGS  SCRIPT run as the job runs it, with 20 studies a measure
In this world the contrastive 8 mm averages hold signals (E) that every autoencoder and every code lacks, so question 1 holds."""
import json
import multiprocessing
import sys
from argparse import Namespace
from pathlib import Path

import both304 as B
import numpy as np
import world384r as M

N = M.N
SEEDS = (42, 1, 2, 3, 4, 5)


def one(t):
    import all371 as X

    k, i, adni = t
    X.score_cmd(Namespace(out=str(adni / f"stage371/parts/bias_{k}_side_{i}.npz"), test="bias", kind=k, how="side", chunk=str(i), adni=str(adni), folds=None))


def make(root):
    import all371 as X
    import score305 as S

    adni, r = Path(root) / "out/burden_feasibility_20261102/adni", np.random.default_rng(6)
    out = adni / "stage406"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    np.save(out / "ids.npy", M.IDS)
    made = lambda s, w, noise: np.stack([s @ r.standard_normal((s.shape[1], w)) / s.shape[1] ** 0.5 + noise * r.standard_normal((N, w)) for _ in range(2)]).astype(np.float32)
    both = np.hstack([M.Z, M.E])
    for kind in ("c", "a", "ce", "ae", "u"):
        for i, s in enumerate(SEEDS):
            z = M.Z[:, :6] if kind == "u" else M.Z
            x = {"code": made(z, 512, 1.5), "last": made(z, 1500, 3.0), "p4": made(z, 256 * 32, 3.0), "p8": made(both if kind[0] == "c" else z, 256 * 64, 3.0)}
            x["p4"][:, :, :5] = 0.25  # no brain there in anybody
            np.savez(out / f"{kind}{s}.npz", **x)
            old = {"c": "R1", "ce": "R1e", "ae": "P1e"}.get(kind)
            if old and i < 3:
                path = adni / X.FILES[old][i][0]
                path.parent.mkdir(parents=True, exist_ok=True)
                S.save(path.parent, path.stem, {a: x["code"][:, b] for a, b in M.SPLIT.items()}, {a: M.IDS[b] for a, b in M.SPLIT.items()}, {"made": "up"})
    B.table = M.table
    with multiprocessing.get_context("fork").Pool(6) as pool:
        pool.map(one, [(k, i, adni) for k in ("R1", "R1e", "P1e") for i in range(18)], chunksize=1)
    (out / "logs/export.log").write_text("EXPORT COMPLETE\n")
    (out / "report.json").write_text(json.dumps({"made": "up"}))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        B.table = M.table  # world384r has set 20 studies a measure
        sys.argv = sys.argv[2:]
        import read406

        if sys.argv[1] == "bias":  # forked workers keep the 20 studies; the reading runs with the job's own workers
            import joblib

            with joblib.parallel_config(backend="multiprocessing"):
                read406.main()
        else:
            read406.main()
