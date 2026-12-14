"""Untrained twins (the floors) for the MCC/DCI table, on the CPU. No training; runs/ is only read.

    python causal/metrics_mcc_dci/twins.py OUT_DIR RUN... [--train]

Per run, exactly what `causal_bundle.py RUN OUT --untrained` does (code_audit.load_run with trained=False: the run's
architecture at its own init; causal_bundle.calibrate: TailCode statistics and gauges filled from 960 training
subjects; warm.features on the 1,000 test subjects; causal_bundle.save), written as OUT_DIR/RUN.floor.npz.
--train also writes OUT_DIR/RUN.floor_export.npz: the same twin's code on the 2,000 training subjects and the test
subjects (pool_check.export's layout: code_train, code_test as (2, n, d); zc_test), which the floor of a chart needs.
The device is forced to the CPU.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import causal_bundle  # noqa: E402
import code_audit  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warm  # noqa: E402


def twin(run, out_dir, train_split):
    device = "cpu"
    start = time.time()
    report, model, pool, residual, step = code_audit.load_run(run, device, trained=False)
    args = report["args"]
    root, t1key = args["bank"], args["t1key"]
    if pool is None:
        raise SystemExit(f"{run.name}: the code must come from TailCode's head")
    train = warm.Bank(root, "train", t1key, residual=residual)
    causal_bundle.calibrate(model, pool, train, device)
    test = warm.Bank(root, "test", t1key, int(args.get("test_subjects", 1000)), residual)
    codes = warm.features(model, test, device, pool=pool)["code"]
    extra = {"source_run": str(run), "step": step, "untrained": True, "features": "code"}
    rows = causal_bundle.save(out_dir / f"{run.name}.floor.npz", test, root, t1key, codes, extra)
    line = f"FLOOR {run.name} rows {rows} units {codes[0].shape[1]} seed {args.get('seed')}"
    if train_split:
        codes_train = warm.features(model, train, device, pool=pool)["code"]
        np.savez_compressed(
            out_dir / f"{run.name}.floor_export.npz",
            code_train=np.stack(codes_train).astype(np.float32),
            code_test=np.stack(codes).astype(np.float32),
            zc_test=np.asarray(test.zc, dtype=np.float64),
            meta=json.dumps({"run": run.name, "untrained": True, "bank": root, "t1key": t1key, "residual": residual}),
        )
        line += f"; export train {codes_train[0].shape[0]}"
    print(f"{line} ({time.time() - start:.0f} s)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--train", action="store_true", help="also the twin's training-subject codes (for chart floors)")
    a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        done = (a.out_dir / f"{run.name}.floor.npz").exists() and (
            not a.train or (a.out_dir / f"{run.name}.floor_export.npz").exists()
        )
        if done:
            print(f"reuse {run.name}", flush=True)
            continue
        with torch.no_grad():
            twin(run, a.out_dir, a.train)


if __name__ == "__main__":
    main()
