"""Adds stage 315's made-up runs to the made-up adni/ folder of stage 313's trial_make.py: the autoencoder P1's codes squeezed
to 256, 128 and 64 units (as that script squeezes R1's), at their own stop and at their twin's step. R1 and its narrower codes
hold .05 of planted detail that P1 lacks.   python trial_make.py ADNI_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

import score313 as Z

root = Path(sys.argv[1])
paths_313 = Z.paths
import score315 as Q  # noqa: E402  (after the line above: it replaces Z.paths)
import split311 as X  # noqa: E402

rng = np.random.default_rng(315)
STOP, first = {256: 14000, 128: 16000, 64: 12000}, paths_313(root)
for d in ("stops", "exports"):
    (root / "stage315" / d).mkdir(parents=True, exist_ok=True)
for w in Q.NARROW:
    for s in X.SEEDS:
        twin = int((root / f"stage313/stops/R{w}_s{s}.txt").read_text())
        (root / f"stage315/stops/P{w}_s{s}.txt").write_text(f"{STOP[w]} {twin}\n")
        (root / f"stage315/DONE_P{w}_s{s}").write_text("DONE\n")
files = Q.paths(root)
for w, noise in zip(Q.NARROW, (0, .3, .6)):
    for s in X.SEEDS:
        with np.load(first["P1"][s][0], allow_pickle=True) as d:
            old = {k: d[k] for k in d.files}
        q = np.linalg.qr(rng.standard_normal((512, w)))[0]
        for kind, more in ((f"P{w}", 0), (f"P{w}t", .2)):
            f, step = files[kind][s]
            code = lambda x: (x @ q + (noise + more) * rng.standard_normal((*x.shape[:2], w))).astype(np.float32)
            np.savez(f, **{k: code(v) if k.startswith("code_") else v for k, v in old.items() if k != "meta"}, meta=np.array(json.dumps({"step": step})))
        run = Z.RUN.format(f"c{w}_20k_j3_aerecon5", s)
        rows = [{"step": k, "heldout": {"heldout_loss": .05}, "heldout_recon": .30 + abs(k - STOP[w]) / 1e6} for k in range(0, 20001, 2000)]
        (root / "runs" / run).mkdir(parents=True, exist_ok=True)
        (root / "runs" / run / "report.json").write_text(json.dumps({"history": rows}))
        (root / "logs" / f"{run}.log").write_text("step    50 global 2.100 recon 0.740 1.10s/step\nstep 20000 global 7.006 recon 0.170 1.12s/step\nDONE\n")
print("added", 3 * len(Q.READ_HERE), "made-up exports")
