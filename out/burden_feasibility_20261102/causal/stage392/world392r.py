"""Stage 392's rehearsal of the reading job on made-up people, in the folder of stage 384's rehearsal (world384r.py's people: the second network's made-up code holds signals the first lacks).
   python world392r.py make ADNI                 runs in that checkout, with the job's PYTHONPATH and stage384 beside it
   python world392r.py driver SCRIPT ARGS        SCRIPT with the made-up table"""
import json
import runpy
import sys
from argparse import Namespace
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni):
    import multiprocessing

    import read392 as R
    import score305 as S
    import score376 as T

    adni, r = Path(adni), np.random.default_rng(392)
    o = adni / "stage392"
    for d in ("exports", "curves", "logs"):
        (o / d).mkdir(parents=True, exist_ok=True)
    (adni / "stage330/curves").mkdir(exist_ok=True)
    mix = lambda s: np.stack([s @ r.standard_normal((s.shape[1], 32)) / s.shape[1] ** 0.5 + 1.5 * r.standard_normal((Z.N, 32)) for _ in range(2)])
    for g in R.Q.REGIONS:
        x = mix(np.hstack([Z.Z[:, :8], Z.E]))
        S.save(o / "exports", R.RUN.format(g=g) + "_step04000", {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"step": 4000})
        curve = {"stop": 4000, "curve": [{"step": k, "heldout_loss": 2.0, "top1": 0.6, "train_top1": 0.7} for k in (2000, 4000)]}
        for f in (o / f"curves/F16_{g}_s1.json", adni / f"stage330/curves/F16_{g}_s1.json"):
            f.write_text(json.dumps(curve))
        (o / f"DONE_F16_{g}_s1").write_text("4000\n")
    B.table = Z.table
    of = lambda k: S.export_of(adni / R.Q.CODES[f"Rc{k}"])
    for i, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        f = adni / T.FILES["FF"][i][0]
        f.parent.mkdir(parents=True, exist_ok=True)
        S.save(f.parent, f.stem, {s: np.concatenate([of(a)[0][s], of(b)[0][s]], axis=2) for s in S.SPLITS}, of(a)[1], {})
    global one

    def one(t):
        T.score_cmd(Namespace(out=str(adni / f"stage376/parts/bias_FF_{t[0]}_{t[1]}.npz"), kind="FF", how=t[0], chunk=str(t[1]), adni=str(adni)))

    with multiprocessing.get_context("fork").Pool(6) as pool:
        pool.map(one, [(h, i) for h in R.Q.HOWS for i in range(18)], chunksize=1)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
