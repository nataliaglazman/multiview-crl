"""Stage 246's build check of its trainer copy (rules in causal/stage246/NOTES.md), on the PC, CPU only, on a synthetic
stand-in bank (no ADNI data). Stage 233's check_copy.py, adapted to this stage's one change (--extra-bank).
  - Option unused: stage 233's copy (efd1949e6324, the one H ran) and this copy run the recipe's flags for a few steps
    from the same seed and must leave the same model, TailCode, prediction maps and report history.
  - Joined = one bank: this copy on a main bank (the stand-in's first 40 training rows) with --extra-bank (its other
    24) must leave the same model and report history as stage 233's copy on one bank whose training split holds the
    same 64 rows in the joined order (seed 246) and whose TailCode takes the main bank's interior cells, as the copy
    does by design (the stand-in's brains differ, so 40 and 64 rows give different cells; a driver supplies them).
  - Every row read: an instrumented run with --extra-bank reads every training row of both banks (the code-batch
    rebuild reads all of them) and only validation rows besides; its log names the extra rows' count and digest
    (extra246's bank_digest) and its report records them.
  - Refused: no --residual, with --train-rows, an extra bank missing an array.

  python check_copy246.py SOURCE_BANK WORKDIR [--steps 4]

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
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
import check_copy as C205  # noqa: E402  (stage 205's train, largest_gap and sha, unchanged)

sys.path.remove(str(STAGE205))
sys.path.insert(0, str(HERE))
import extra246  # noqa: E402

COPY233 = "efd1949e6324"
KEEP = ["--keep-checkpoints"]
KEYS = ("t1_04", "flair", "t1_04_res", "flair_res")
MAIN, EXTRA, VAL = 40, 24, 32

DRIVER = r"""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import warm
reads = {}
original = warm.stacked_views
def recording(t1, flair, residuals, indices, order):
    reads.setdefault(str(getattr(t1, "filename", "?")), set()).update(int(i) for i in np.asarray(indices))
    return original(t1, flair, residuals, indices, order)
warm.stacked_views = recording
out_json = sys.argv[2]
sys.argv = ["warm.py"] + sys.argv[3:]
warm.main()
json.dump({k: sorted(v) for k, v in reads.items()}, open(out_json, "w"))
print("DRIVER DONE", flush=True)
"""


CELLS_DRIVER = r"""
import sys
sys.path.insert(0, sys.argv[1])
import warm
original = warm.interior_cells
cells_root = sys.argv[2]
warm.interior_cells = lambda root, occupancy=0.9: original(cells_root, occupancy)
sys.argv = ["warm.py"] + sys.argv[3:]
warm.main()
print("DRIVER DONE", flush=True)
"""
FLAGS = ["--pool", "tail", "--t1key", "t1_04", "--real", "--residual", "--jitter", "3", "--rotate", "3", "--patch-weight",
         "0", "--contrastive-loss-type", "infonce", "--predict-weight", "1", "--content-units", "20", "--code-batches",
         "500", "--code-neighbours", "31", "--seed", "42", "--device", "cpu"]


def train_cells(folder, bank, out, steps, cells_root, extra=()):
    """C205.train's run of the copy in ``folder`` with TailCode's interior cells taken from ``cells_root``."""
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONWARNINGS="ignore")
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run([sys.executable, "-c", CELLS_DRIVER, str(folder), str(cells_root), str(bank), str(out),
                               "cold", str(steps), str(steps // 2), *FLAGS, *extra], stdout=f,
                              stderr=subprocess.STDOUT, env=env)
    text = log.read_text()
    if done.returncode != 0 or "DRIVER DONE" not in text:
        raise SystemExit(f"the run on {bank} with {cells_root}'s cells failed (log {log}):\n" + text[-3000:])
    return text


def write_bank(out, train_rows, source):
    """A bank whose training split is ``train_rows`` of the source's training split (in that order) and whose
    validation split is the source's first VAL rows."""
    out.mkdir(parents=True, exist_ok=True)
    for key in KEYS:
        rows = np.asarray(np.load(source / f"train_{key}.npy", mmap_mode="r")[: MAIN + EXTRA])
        np.save(out / f"train_{key}.npy", rows[np.asarray(train_rows)])
        np.save(out / f"val_{key}.npy", np.asarray(np.load(source / f"val_{key}.npy", mmap_mode="r")[:VAL]))
    return out


def history(run):
    return json.dumps(json.loads((run / "report.json").read_text())["history"], sort_keys=True)


def refused(copy, bank, work, name, extra_flags, expect):
    out = work / f"refused_{name.replace(' ', '_')}"
    flags = ["--pool", "tail", "--t1key", "t1_04", "--real", "--patch-weight", "0", "--contrastive-loss-type",
             "infonce", "--predict-weight", "1", "--content-units", "20", "--code-batches", "500", "--code-neighbours",
             "31", "--seed", "42", "--device", "cpu", *extra_flags]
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
    copy, copy233 = HERE / "warm.py", HERE.parent / "stage233" / "warm.py"
    if C205.sha(copy233) != COPY233:
        raise SystemExit(f"stage233/warm.py is not {COPY233}")
    if a.work.exists():
        shutil.rmtree(a.work)
    total = MAIN + EXTRA
    whole = write_bank(a.work / "whole", np.arange(total), a.source)
    main_bank = write_bank(a.work / "main", np.arange(MAIN), a.source)
    extra = a.work / "extra"
    extra.mkdir()
    for key in KEYS:
        np.save(extra / f"train_{key}.npy", np.load(whole / f"train_{key}.npy")[MAIN:])
    order = np.random.default_rng(246).permutation(total)
    joined = write_bank(a.work / "joined", order, a.source)
    print("copy", C205.sha(copy), "stage 233's copy", C205.sha(copy233),
          f"stand-in: main {MAIN} + extra {EXTRA} training rows, {VAL} validation rows", flush=True)

    sys.path.insert(0, str(HERE))
    import warm  # this copy; only its torch-free helpers are used here

    cells = [warm.interior_cells(str(b)) for b in (main_bank, joined)]
    print(f"interior cells: main bank {int(cells[0].sum())}, joined bank {int(cells[1].sum())}, "
          f"equal {bool(np.array_equal(*cells))} (the reference run takes the main bank's)", flush=True)
    ok = True

    ok &= refused(copy, main_bank, a.work, "no residual", ["--extra-bank", str(extra)], "--extra-bank needs")
    rows_file = a.work / "rows.npy"
    np.save(rows_file, np.arange(MAIN, dtype=np.int64))
    ok &= refused(copy, main_bank, a.work, "with train rows",
                  ["--residual", "--extra-bank", str(extra), "--train-rows", str(rows_file)], "--extra-bank needs")
    broken = a.work / "extra_broken"
    shutil.copytree(extra, broken)
    (broken / "train_flair_res.npy").unlink()
    ok &= refused(copy, main_bank, a.work, "missing array", ["--residual", "--extra-bank", str(broken)], "has no")

    C205.train(copy233, whole, a.work / "run_233", a.steps, KEEP)
    log_copy = C205.train(copy, whole, a.work / "run_copy", a.steps, KEEP)
    gap = C205.largest_gap(a.work / "run_233", a.work / "run_copy")
    same = history(a.work / "run_233") == history(a.work / "run_copy")
    unused = gap == 0.0 and same and "extra bank" not in log_copy
    ok &= unused
    print(f"option unused: largest difference {gap:.3g}; reports {'equal' if same else 'DIFFER'}", flush=True)

    train_cells(copy233.parent, joined, a.work / "run_joined_233", a.steps, main_bank, KEEP)
    log_extra = C205.train(copy, main_bank, a.work / "run_extra", a.steps, KEEP + ["--extra-bank", str(extra)])
    gap = C205.largest_gap(a.work / "run_joined_233", a.work / "run_extra")
    same = history(a.work / "run_joined_233") == history(a.work / "run_extra")
    rows, digest, _ = extra246.bank_digest(extra, "t1_04")
    named = f"extra bank: {rows} rows from {extra} (sha256 {digest}); training set {MAIN} + {EXTRA} = {total}" in log_extra
    record = json.loads((a.work / "run_extra" / "report.json").read_text()).get("extra_bank", {})
    recorded = record.get("sha256") == digest and record.get("rows") == EXTRA and record.get("main_rows") == MAIN
    ok &= gap == 0.0 and same and named and recorded
    print(f"joined = one bank in the joined order: largest difference {gap:.3g}; reports {'equal' if same else 'DIFFER'};"
          f" log names count and digest {named}; report records them {recorded}", flush=True)

    flags = ["--pool", "tail", "--t1key", "t1_04", "--real", "--residual", "--jitter", "3", "--rotate", "3",
             "--patch-weight", "0", "--contrastive-loss-type", "infonce", "--predict-weight", "1", "--content-units",
             "20", "--code-batches", "500", "--code-neighbours", "31", "--seed", "42", "--device", "cpu", *KEEP,
             "--extra-bank", str(extra)]
    run, reads_json = a.work / "run_reads", a.work / "reads.json"
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONWARNINGS="ignore")
    log = run.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run([sys.executable, "-c", DRIVER, str(HERE), str(reads_json), str(main_bank), str(run),
                               "cold", str(a.steps), str(a.steps // 2), *flags], stdout=f, stderr=subprocess.STDOUT,
                              env=env)
    text = log.read_text()
    if done.returncode != 0 or "DRIVER DONE" not in text:
        raise SystemExit(f"the instrumented run failed (log {log}):\n" + text[-3000:])
    reads = json.loads(reads_json.read_text())
    want = {str(main_bank / "train_t1_04.npy"): list(range(MAIN)), str(extra / "train_t1_04.npy"): list(range(EXTRA))}
    every = all(reads.get(k) == v for k, v in want.items())
    others = sorted(k for k in reads if k not in want)
    only_val = others == [str(main_bank / "val_t1_04.npy")] and max(reads[others[0]]) < VAL
    ok &= every and only_val
    print(f"every training row of both banks read: {every}; besides them only validation rows: {only_val}", flush=True)
    print("CHECK COPY", "PASSES" if ok else "FAILS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
