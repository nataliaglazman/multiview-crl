"""Stage 253's copy check (rules in causal/stage253/NOTES.md), on the PC, CPU only, on a synthetic stand-in bank (no
ADNI data). Stage 233's check_copy.py, adapted to this stage's one change (--rebuild-gauge).
  - Default and --rebuild-gauge stored: stage 220's copy (f7e9b6412679, the one CV ran) and this copy run the recipe's
    flags for a few steps from the same seed and must leave the same model, TailCode, prediction maps and report
    history, with no rebuild-gauge line in the log.
  - --rebuild-gauge recomputed: an instrumented run (a rebuild every 2 steps, a checkpoint every 2) records every
    rebuild's neighbours and every gauge recompute. It must train and differ, log the recomputed gauge at every rebuild
    and record the option in its report. The neighbours built at step t + 1 must equal, row for row,
    cb.nearest_neighbours of the codes the checkpoint at step t gives in the recomputed gauge, and differ from the
    stored gauge's. Each recompute must leave torch's random state as it found it, and at the first rebuild the running
    statistics are BatchNorm's starting values (mean 0, variance 1).
  - Refused: --rebuild-gauge recomputed without --code-batches, and with --pool gap. (--remainder-units needs
    --uniform, which --code-batches already refuses.)
  - The recomputed run reloads through code_audit.load_run with this copy as warm and gives finite 20-unit codes.

  python check_copy253.py SOURCE_BANK WORKDIR [--steps 4]

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STAGE205 = HERE.parent / "stage205"
sys.path.insert(0, str(STAGE205))
import check_copy as C205  # noqa: E402  (stage 205's stand_in, train, largest_gap and sha, unchanged)

sys.path.remove(str(STAGE205))
COPY220 = "f7e9b6412679"
KEEP = ["--keep-checkpoints"]
THREADS = 4  # C205.train's thread count; the instrumented runs and the recomputation here use it too
STEPS, EVERY, REBUILD = 6, 2, 2  # rebuilds at steps 1, 3, 5; checkpoints at 2, 4, 6
LINE = re.compile(r"^step +(\d+) rebuild gauge recomputed over (\d+) training subjects; running statistics from it: "
                  r"T1 mean shift median [0-9.]+ p90 [0-9.]+ SD, FLAIR mean shift median [0-9.]+ p90 [0-9.]+ SD$")

DRIVER = r"""
import json, sys
import numpy as np
import torch
sys.path.insert(0, sys.argv[1])
import data.cluster_batches as cb
import warm
calls, recomputes = [], []
original_nn = cb.nearest_neighbours
def recording_nn(features, count):
    out = original_nn(features, count)
    calls.append(np.array(out))
    return out
cb.nearest_neighbours = recording_nn
original_rp = warm.recalibrated_pool
def recording_rp(model, pool, bank, device, batch=32):
    before = torch.get_rng_state()
    start = all(bool(torch.all(g.running_mean == 0)) and bool(torch.all(g.running_var == 1)) for g in pool.gauges)
    fresh = original_rp(model, pool, bank, device, batch)
    recomputes.append({"caller": sys._getframe(1).f_code.co_name, "rng_same": bool(torch.equal(before,
                       torch.get_rng_state())), "running_start": start, "n": len(bank)})
    return fresh
warm.recalibrated_pool = recording_rp
out = sys.argv[2]
sys.argv = ["warm.py"] + sys.argv[3:]
try:
    warm.main()
finally:
    np.savez(out, **{f"call{i}": c for i, c in enumerate(calls)})
    json.dump(recomputes, open(out + ".json", "w"))
print("DRIVER DONE", flush=True)
"""

FLAGS = ["--pool", "tail", "--t1key", "t1_04", "--real", "--residual", "--jitter", "3", "--rotate", "3",
         "--patch-weight", "0", "--contrastive-loss-type", "infonce", "--predict-weight", "1", "--content-units", "20",
         "--code-neighbours", "31", "--seed", "42", "--device", "cpu"]


def history(run):
    return json.dumps(json.loads((run / "report.json").read_text())["history"], sort_keys=True)


def refused(copy_py, bank, work, name, flags, expect):
    out = work / f"refused_{name.replace(' ', '_')}"
    done = subprocess.run([sys.executable, str(copy_py), str(bank), str(out), "cold", "2", "1", *flags],
                          capture_output=True, text=True, env=dict(os.environ, PYTHONWARNINGS="ignore"))
    ok = done.returncode != 0 and expect in (done.stderr + done.stdout)
    print(f"refused, {name}: {ok}" + ("" if ok else f" ({(done.stderr + done.stdout)[-300:]})"), flush=True)
    return ok


def instrumented(bank, run, recorded, extra):
    """This copy through DRIVER: STEPS steps, a checkpoint every EVERY, a rebuild every REBUILD."""
    flags = [*FLAGS[:-4], "--code-batches", str(REBUILD), *FLAGS[-4:], *KEEP, *extra]
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS), PYTHONWARNINGS="ignore")
    log = run.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run([sys.executable, "-c", DRIVER, str(HERE), str(recorded), str(bank), str(run), "cold",
                               str(STEPS), str(EVERY), *flags], stdout=f, stderr=subprocess.STDOUT, env=env)
    text = log.read_text()
    if done.returncode != 0 or "DRIVER DONE" not in text:
        raise SystemExit(f"the instrumented run failed (log {log}):\n" + text[-3000:])
    with np.load(recorded) as d:
        calls = [d[f"call{i}"] for i in range(len(d.files))]
    return text, calls, json.loads(Path(str(recorded) + ".json").read_text())


def load_checkpoints(run, steps):
    """{step: (model, pool)}: code_audit.load_run's architecture with each kept checkpoint loaded (stage 248's)."""
    import code_audit

    _, model, pool, _, _ = code_audit.load_run(run, "cpu")
    out = {}
    for step in steps:
        state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")
        assert int(state["step"]) == step, (step, state["step"])
        m, p = copy.deepcopy(model), copy.deepcopy(pool)
        m.load_state_dict(state["model"])
        p.load_state_dict(state["pool"])
        out[step] = (m.eval(), p.eval())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--steps", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(THREADS)
    copy_py, copy220 = HERE / "warm.py", HERE.parent / "stage220" / "warm.py"
    if C205.sha(copy220) != COPY220:
        raise SystemExit(f"stage220/warm.py is not {COPY220}")
    if a.work.exists():
        shutil.rmtree(a.work)
    bank = C205.stand_in(a.source, a.work / "bank")
    n = int(np.load(bank / "train_t1_04.npy", mmap_mode="r").shape[0])
    print("copy", C205.sha(copy_py), "stage 220's copy", C205.sha(copy220), f"stand-in training rows {n}", flush=True)

    ok = refused(copy_py, bank, a.work, "without --code-batches", [*FLAGS[:-6], "--uniform", *FLAGS[-4:],
                                                                  "--rebuild-gauge", "recomputed"],
                 "--rebuild-gauge recomputed needs --code-batches")
    units = FLAGS.index("--content-units")  # --pool gap refuses --content-units first
    gap_flags = ["--pool", "gap", *FLAGS[2:units], *FLAGS[units + 2:-4], "--code-batches", "500", *FLAGS[-4:],
                 "--rebuild-gauge", "recomputed"]
    ok &= refused(copy_py, bank, a.work, "with --pool gap", gap_flags, "--rebuild-gauge recomputed needs --code-batches")

    C205.train(copy220, bank, a.work / "run_220", a.steps, KEEP)
    logs = {}
    for name, extra in (("default", []), ("stored", ["--rebuild-gauge", "stored"])):
        logs[name] = C205.train(copy_py, bank, a.work / f"run_{name}", a.steps, KEEP + extra)
        gap = C205.largest_gap(a.work / "run_220", a.work / f"run_{name}")
        same = history(a.work / "run_220") == history(a.work / f"run_{name}")
        quiet = "rebuild gauge" not in logs[name]
        ok &= gap == 0.0 and same and quiet
        print(f"{name}: largest difference from stage 220's copy {gap:.3g}; report history "
              f"{'equal' if same else 'DIFFERS'}; no rebuild-gauge line {quiet}", flush=True)

    run_r, run_s = a.work / "run_recomputed", a.work / "run_stored6"
    text_r, calls_r, recomputes = instrumented(bank, run_r, a.work / "rebuilds_recomputed.npz",
                                               ["--rebuild-gauge", "recomputed"])
    text_s, calls_s, recomputes_s = instrumented(bank, run_s, a.work / "rebuilds_stored.npz", [])
    rebuild_steps = list(range(1, STEPS + 1, REBUILD))
    lines = [LINE.match(x) for x in text_r.splitlines() if "rebuild gauge" in x]
    logged = (all(lines) and [int(m[1]) for m in lines] == rebuild_steps and all(int(m[2]) == n for m in lines))
    record = json.loads((run_r / "report.json").read_text())["args"].get("rebuild_gauge")
    trains = C205.largest_gap(run_s, run_r) > 0
    ok &= logged and record == "recomputed" and trains and len(calls_r) == len(rebuild_steps)
    print(f"recomputed, instrumented ({STEPS} steps, rebuilds at {rebuild_steps}): one rebuild-gauge line per rebuild "
          f"{logged}; report records '{record}'; differs from the stored run {trains}", flush=True)
    in_loop = [r for r in recomputes if r["caller"] == "main"]
    rng = all(r["rng_same"] for r in recomputes) and len(in_loop) == len(rebuild_steps)
    start = bool(in_loop) and in_loop[0]["running_start"] and not any(r["running_start"] for r in in_loop[1:])
    no_loop_s = not any(r["caller"] == "main" for r in recomputes_s)
    ok &= rng and start and no_loop_s
    print(f"recomputes: {len(in_loop)} in the training loop, {len(recomputes) - len(in_loop)} in evaluation; torch's "
          f"random state unchanged by every one {rng}; running statistics at BatchNorm's start at the first rebuild "
          f"only {start}; the stored run recomputes none in its loop {no_loop_s}", flush=True)

    sys.path.insert(0, str(HERE))
    import code_audit
    import data.cluster_batches as cb

    assert Path(code_audit.warm.__file__).resolve() == copy_py.resolve(), code_audit.warm.__file__
    warm = code_audit.warm
    train = warm.Bank(str(bank), "train", "t1_04", None, True, real=True)
    states = load_checkpoints(run_r, [s for s in range(EVERY, STEPS, EVERY)])
    for step, (model, pool) in states.items():
        index = rebuild_steps.index(step + 1)
        recomputed = warm.features(model, train, "cpu", pool=warm.recalibrated_pool(model, pool, train, "cpu"))["code"]
        stored = warm.features(model, train, "cpu", pool=pool)["code"]
        mine = cb.nearest_neighbours(np.concatenate(recomputed, 1), 31)
        theirs = cb.nearest_neighbours(np.concatenate(stored, 1), 31)
        rows = int(np.sum(np.all(mine == calls_r[index], axis=1)))
        other = int(np.sum(np.all(theirs == calls_r[index], axis=1)))
        exact = rows == n
        ok &= exact and other < n
        print(f"checkpoint {step}: recomputed-gauge neighbours equal the rebuild at step {step + 1} in {rows} of {n} "
              f"rows; stored-gauge neighbours equal it in {other} of {n}", flush=True)
    first_differs = not np.array_equal(calls_r[0], calls_s[0])
    ok &= first_differs
    print(f"step 1: the recomputed run's first neighbours differ from the stored run's {first_differs} (the stored "
          f"gauge starts at mean 0, variance 1)", flush=True)

    _, model, pool, _, step = code_audit.load_run(run_r, "cpu")
    val = warm.Bank(str(bank), "val", "t1_04", 8, True, real=True)
    codes = warm.features(model, val, "cpu", pool=pool)["code"]
    loads = step == STEPS and all(np.isfinite(c).all() and c.shape == (8, 20) for c in codes)
    ok &= loads
    print(f"the recomputed run reloads for export (code_audit.load_run, this copy as warm): {loads}", flush=True)
    print("CHECK COPY", "PASSES" if ok else "FAILS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
