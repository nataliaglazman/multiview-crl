"""Stage 277's bundle (rules in causal/stage277/NOTES.md): a --backbone ae --cut-residual run's code on the synthetic
bank's 1,000 test subjects in causal_bundle.py's format (causal_bundle.save, unchanged). causal_bundle.py's own loader
(code_audit.load_run) builds only the recipe's network, so the trained run is loaded by stage 267's warm.load_ae_run.
--untrained gives the run's network at its own start: E512's two-channel draw at the run's seed with the residual
channel cut, as the trainer builds it (warm.load_ae_run's untrained network is a one-channel draw, which is not the
start). E's network has no gauge, so there are no statistics to calibrate. --pool also writes the codes of the first
1,000 training subjects and of the test subjects (both views) for the described top-1.

    python causal/stage277/bundle277.py RUN OUT.npz [--untrained] [--pool POOL.npz]

Run from the repo root with causal/stage267 first on PYTHONPATH (warm is stage 267's copy), then the stage root, the
shim and the repo root.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import causal_bundle
import warm

WARM_SHA = "cee2a4d38d02"
TRAIN_SUBJECTS = 1000


def check_trainer():
    if not warm.__file__.endswith("/stage267/warm.py") or causal_bundle.warm is not warm:
        raise SystemExit(f"warm is {warm.__file__} (causal_bundle's {causal_bundle.warm.__file__}), not stage 267's copy")
    got = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12]
    if got != WARM_SHA:
        raise SystemExit(f"stage 267's warm.py is {got}, not {WARM_SHA}")


def load_start(run, device):
    """The run's network at step 0, built as the trainer builds it: (report, model, pool, residual, step)."""
    report = json.loads((Path(run) / "report.json").read_text())
    a = report["args"]
    args = warm.run_args()
    seed = args.model_seed if a.get("seed", "None") == "None" else int(a["seed"])
    torch.manual_seed(seed)
    model = warm.T.build_encoder(args)
    edge = int(np.load(f"{a['bank']}/train_{a['t1key']}.npy", mmap_mode="r").shape[-1])
    pool = warm.ae_arm(model, seed, 2, edge, int(a["content_units"]))
    warm.cut_residual_channel(model)
    return report, model.to(device).eval(), pool.to(device).eval(), False, 0


def load(run, device, trained=True):
    report = json.loads((Path(run) / "report.json").read_text())
    a = report["args"]
    if a.get("backbone") != "ae" or a.get("cut_residual") != "True" or a.get("residual") == "True":
        raise SystemExit(f"{run} is not a --backbone ae --cut-residual run")
    return warm.load_ae_run(run, device, trained=True) if trained else load_start(run, device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--untrained", action="store_true", help="The run's network at its own start: the floor")
    p.add_argument("--pool", type=Path, help="Also write training and test codes here (the top-1 description)")
    a = p.parse_args()
    check_trainer()
    device = warm.pick_device()
    report, model, pool, residual, step = load(a.run, device, trained=not a.untrained)
    args = report["args"]
    root, t1key = args["bank"], args["t1key"]
    test = warm.Bank(root, "test", t1key, int(args.get("test_subjects", 1000)), residual)
    codes = warm.features(model, test, device, pool=pool)["code"]
    if not all(np.isfinite(c).all() for c in codes):
        raise SystemExit(f"{a.run}: the code is not finite")
    extra = {
        "source_run": str(a.run),
        "step": step,
        "untrained": a.untrained,
        "features": "code",
        "loader": "stage 277 bundle277.py (stage 267 warm.load_ae_run; untrained: the cut two-channel start)",
    }
    rows = causal_bundle.save(a.out, test, root, t1key, codes, extra)
    if a.pool is not None:
        train = warm.Bank(root, "train", t1key, TRAIN_SUBJECTS, residual)
        seen = warm.features(model, train, device, pool=pool)["code"]
        a.pool.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            a.pool,
            code_train=np.stack(seen).astype(np.float32),
            code_test=np.stack(codes).astype(np.float32),
            zc_test=np.asarray(test.zc, dtype=np.float32),
            meta=json.dumps({**extra, "train_subjects": TRAIN_SUBJECTS}),
        )
    print("BUNDLE", a.out, "rows", rows, "units", codes[0].shape[1], "step", step, "untrained", a.untrained)


if __name__ == "__main__":
    main()
