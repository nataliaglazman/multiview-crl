"""Stage 326's codes at several steps of one run (rules: NOTES.md, "The training length changed"): the 1,000 test people through each
kept network (RUN/model_STEP.pt) and through the network at its untrained start. Loader and file format are those of stage 277's
bundle277.py, unchanged: a kept network is loaded as that file loads a finished run (it reads RUN/model.pt, so it is given a folder
that links the run's report and the kept network).

    python codes326.py RUN OUT_DIR STEP [STEP ...]      writes OUT_DIR/NAME.s20000.npz ... and NAME.floor.npz; what is there is kept

Run from the repository root with stage 267's folder first on PYTHONPATH, then the stage root, the shim and the repository root."""

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
import causal_bundle  # noqa: E402
import numpy as np  # noqa: E402
import warm  # noqa: E402

sys.path.append(str(HERE.parent / "stage277"))
import bundle277 as B  # noqa: E402


def write(run, out, loaded, step, untrained, device):
    report, model, pool, residual, at = loaded
    if at != step or residual:
        raise SystemExit(f"{run}: the network is at step {at}, not {step}")
    args = report["args"]
    test = warm.Bank(args["bank"], "test", args["t1key"], int(args.get("test_subjects", 1000)), residual)
    codes = warm.features(model, test, device, pool=pool)["code"]
    if not all(np.isfinite(c).all() for c in codes):
        raise SystemExit(f"{run} step {step}: the code is not finite")
    extra = {"source_run": str(run), "step": step, "untrained": untrained, "features": "code",
             "loader": "stage 326 codes326.py (stage 277 bundle277.py's loader)"}
    part = out.with_name(f"{out.name}.{os.getpid()}.part.npz")  # two writers at once cannot mix their files
    causal_bundle.save(part, test, args["bank"], args["t1key"], codes, extra)
    os.replace(part, out)


def main(run, folder, steps):
    B.check_trainer()
    run, folder, device = Path(run), Path(folder), warm.pick_device()
    folder.mkdir(parents=True, exist_ok=True)
    trained = int(json.loads((run / "report.json").read_text())["args"]["steps"])
    for step in steps:
        out = folder / f"{run.name}.s{step:05d}.npz"
        if out.exists():
            continue
        if step > trained:
            raise SystemExit(f"{run} was not to train to step {step}")
        with tempfile.TemporaryDirectory() as d:
            os.symlink((run / "report.json").resolve(), Path(d) / "report.json")
            os.symlink((run / f"model_{step:05d}.pt").resolve(strict=True), Path(d) / "model.pt")
            write(run, out, B.load(d, device), step, False, device)
    floor = folder / f"{run.name}.floor.npz"
    if not floor.exists():
        write(run, floor, B.load(run, device, trained=False), 0, True, device)
    print("CODES", run.name, "steps", *steps, "and the untrained start", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]])
