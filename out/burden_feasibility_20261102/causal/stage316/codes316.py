"""Stage 316's codes (rules: causal/stage316/NOTES.md): a --backbone ae --cut-residual run's 8 units at its kept checkpoints
(model_STEP.pt), T1 and FLAIR, for the 1,000 test subjects and the first 1,000 training subjects. Each checkpoint is loaded by
stage 267's warm.load_ae_run, unchanged, as stage 277's bundler loads a finished run (it reads RUN/model.pt, so it is given a
folder that links the run's report and that checkpoint).
    python codes316.py RUN OUT.npz STEP [STEP ...]
Run from the repo root with stage 267's folder first on PYTHONPATH, then the stage root, the shim and the repo root.
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import warm

WARM_SHA = "cee2a4d38d02"
SUBJECTS = 1000


def main():
    run, out, steps = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), [int(x) for x in sys.argv[3:]]
    if not steps:
        raise SystemExit(__doc__)
    got = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12]
    if got != WARM_SHA:
        raise SystemExit(f"{warm.__file__} is {got}, not stage 267's {WARM_SHA}")
    a = json.loads((run / "report.json").read_text())["args"]
    if a.get("backbone") != "ae" or a.get("cut_residual") != "True" or a.get("residual") == "True":
        raise SystemExit(f"{run} is not a --backbone ae --cut-residual run")
    device = warm.pick_device()
    banks = {split: warm.Bank(a["bank"], split, a["t1key"], SUBJECTS, False) for split in ("train", "test")}
    arrays = {f"zc_{k}": np.asarray(b.zc, np.float32) for k, b in banks.items()}
    for step in steps:
        with tempfile.TemporaryDirectory() as d:
            os.symlink(run / "report.json", Path(d) / "report.json")
            os.symlink(run / f"model_{step:05d}.pt", Path(d) / "model.pt")
            _, model, pool, residual, at = warm.load_ae_run(d, device)
        if at != step or residual:
            raise SystemExit(f"{run}: model_{step:05d}.pt holds step {at}")
        for split, bank in banks.items():
            code = np.stack([np.asarray(c, np.float32) for c in warm.features(model, bank, device, pool=pool)["code"]])
            if code.shape != (2, SUBJECTS, int(a["content_units"])) or not np.isfinite(code).all():
                raise SystemExit(f"{run} step {step}: {split} codes {code.shape}")
            arrays[f"{split}_{step}"] = code
    meta = {"source_run": str(run), "bank": a["bank"], "seed": a["seed"], "steps": steps, "trained_steps": a["steps"]}
    part = out.with_name(out.name + ".part.npz")
    np.savez_compressed(part, **arrays, meta=json.dumps(meta))
    os.replace(part, out)
    print("CODES", out, "steps", *steps, flush=True)


if __name__ == "__main__":
    main()
