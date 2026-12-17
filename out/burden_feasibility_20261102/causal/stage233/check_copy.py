"""Stage 233's build check (rules in causal/stage233/NOTES.md), on the PC, CPU only, on a synthetic stand-in bank (no
ADNI data). Stage 220's check_copy.py, adapted to this stage's one change (--train-rows).
  - Option unused: stage 220's copy (f7e9b6412679, the one CV ran) and this copy run the recipe's flags for a few steps
    from the same seed and must leave the same model, TailCode, prediction maps and report.
  - Every row listed: this copy with --train-rows naming all training rows must leave the same model and report as
    without the option, so the option changes nothing but which rows are read.
  - Half the rows listed: the run trains on other subjects (its model differs), and an instrumented run records every
    row read from the training split's arrays: the training batches, the code-batch rebuilds, the prediction term's
    whitening sample, the gauge readouts and the log's training-subject readouts must read exactly the listed rows.
    The log names the rows' count and the file's sha256, and the report records them.
  - Refused: a missing file, a repeated row, a row past the split's end and fewer rows than one batch.

  python check_copy.py SOURCE_BANK WORKDIR [--steps 4]

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE205 = HERE.parent / "stage205"
sys.path.insert(0, str(STAGE205))
import check_copy as C205  # noqa: E402  (stage 205's stand_in, train, largest_gap and sha, unchanged)

sys.path.remove(str(STAGE205))
COPY220 = "f7e9b6412679"
KEEP = ["--keep-checkpoints"]  # the jobs keep every checkpoint (CV did too); the step-10,000 export reads them
HALF_SEED = 233

DRIVER = r"""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import warm
reads = {"train": set(), "other": 0}
original = warm.stacked_views
def recording(t1, flair, residuals, indices, order):
    if "/train_" in str(getattr(t1, "filename", "")):
        reads["train"].update(int(i) for i in np.asarray(indices))
    else:
        reads["other"] += len(indices)
    return original(t1, flair, residuals, indices, order)
warm.stacked_views = recording
out_json = sys.argv[2]
sys.argv = ["warm.py"] + sys.argv[3:]
warm.main()
json.dump({"train": sorted(reads["train"]), "other": reads["other"]}, open(out_json, "w"))
print("DRIVER DONE", flush=True)
"""


def history(run):
    return json.dumps(json.loads((run / "report.json").read_text())["history"], sort_keys=True)


def refused(copy, bank, work, name, rows_file, expect):
    out = work / f"refused_{name}"
    flags = ["--pool", "tail", "--t1key", "t1_04", "--real", "--residual", "--patch-weight", "0",
             "--contrastive-loss-type", "infonce", "--predict-weight", "1", "--content-units", "20", "--code-batches",
             "500", "--code-neighbours", "31", "--seed", "42", "--device", "cpu", "--train-rows", str(rows_file)]
    done = subprocess.run([sys.executable, str(copy), str(bank), str(out), "cold", "2", "1", *flags],
                          capture_output=True, text=True, env=dict(os.environ, PYTHONWARNINGS="ignore"))
    ok = done.returncode != 0 and expect in (done.stderr + done.stdout)
    print(f"refused, {name}: {ok}", flush=True)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--steps", type=int, default=4)
    a = p.parse_args()
    copy, copy220 = HERE / "warm.py", HERE.parent / "stage220" / "warm.py"
    if C205.sha(copy220) != COPY220:
        raise SystemExit(f"stage220/warm.py is not {COPY220}")
    if a.work.exists():
        shutil.rmtree(a.work)
    bank = C205.stand_in(a.source, a.work / "bank")
    n = int(np.load(bank / "train_t1_04.npy", mmap_mode="r").shape[0])
    print("copy", C205.sha(copy), "stage 220's copy", C205.sha(copy220), f"stand-in training rows {n}", flush=True)

    every = a.work / "rows_all.npy"
    np.save(every, np.arange(n, dtype=np.int64))
    half = np.sort(np.random.default_rng(HALF_SEED).choice(n, n // 2, replace=False)).astype(np.int64)
    half_file = a.work / "rows_half.npy"
    np.save(half_file, half)
    half_sha = hashlib.sha256(half_file.read_bytes()).hexdigest()

    ok = refused(copy, bank, a.work, "missing file", a.work / "no_such_rows.npy", "is not a file")
    for name, rows in (("a repeated row", np.r_[0, np.arange(n - 1)]), ("a row past the end", np.arange(1, n + 1)),
                       ("fewer rows than a batch", np.arange(31))):
        f = a.work / f"rows_{name.replace(' ', '_')}.npy"
        np.save(f, np.asarray(rows, dtype=np.int64))
        ok &= refused(copy, bank, a.work, name, f, "distinct increasing rows")

    C205.train(copy220, bank, a.work / "run_220", a.steps, KEEP)
    log_copy = C205.train(copy, bank, a.work / "run_copy", a.steps, KEEP)
    gap = C205.largest_gap(a.work / "run_220", a.work / "run_copy")
    same = history(a.work / "run_220") == history(a.work / "run_copy")
    unused = gap == 0.0 and same and "training rows" not in log_copy
    ok &= unused
    print(f"option unused: largest difference {gap:.3g}; reports {'equal' if same else 'DIFFER'}", flush=True)

    log_all = C205.train(copy, bank, a.work / "run_all", a.steps, KEEP + ["--train-rows", str(every)])
    gap = C205.largest_gap(a.work / "run_copy", a.work / "run_all")
    same = history(a.work / "run_copy") == history(a.work / "run_all")
    named = f"training rows: {n} of {n} from" in log_all
    ok &= gap == 0.0 and same and named
    print(f"every row listed: largest difference {gap:.3g} from the run without the option; reports "
          f"{'equal' if same else 'DIFFER'}; log names the rows {named}", flush=True)

    flags = ["--pool", "tail", "--t1key", "t1_04", "--real", "--residual", "--jitter", "3", "--rotate", "3",
             "--patch-weight", "0", "--contrastive-loss-type", "infonce", "--predict-weight", "1", "--content-units",
             "20", "--code-batches", "500", "--code-neighbours", "31", "--seed", "42", "--device", "cpu", *KEEP,
             "--train-rows", str(half_file)]
    run_half, reads_json = a.work / "run_half", a.work / "reads_half.json"
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONWARNINGS="ignore")
    log = run_half.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run([sys.executable, "-c", DRIVER, str(HERE), str(reads_json), str(bank), str(run_half),
                               "cold", str(a.steps), str(a.steps // 2), *flags], stdout=f, stderr=subprocess.STDOUT,
                              env=env)
    text = log.read_text()
    if done.returncode != 0 or "DRIVER DONE" not in text:
        raise SystemExit(f"the instrumented half run failed (log {log}):\n" + text[-3000:])
    reads = json.loads(reads_json.read_text())
    exact = reads["train"] == half.tolist()
    named = f"training rows: {len(half)} of {n} from {half_file} (sha256 {half_sha})" in text
    record = json.loads((run_half / "report.json").read_text()).get("train_rows", {})
    recorded = record.get("sha256") == half_sha and record.get("n") == len(half) and record.get("of") == n
    gap = C205.largest_gap(a.work / "run_copy", run_half)
    ok &= exact and named and recorded and gap > 0
    print(f"half listed ({len(half)} of {n}): rows read from the training split = the listed rows {exact} "
          f"({len(reads['train'])} distinct read; {reads['other']} other-split reads); log names count and sha256 "
          f"{named}; report records them {recorded}; model differs from the whole-split run (difference {gap:.3g})",
          flush=True)
    print("CHECK COPY", "PASSES" if ok else "FAILS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
