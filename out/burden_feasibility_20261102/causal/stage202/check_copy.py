"""Stage 202's build check (rules in causal/stage202/NOTES.md), on the PC, CPU only, on a synthetic stand-in bank (no
ADNI data):
  - the cluster's warm.py (69506dc92387) and this stage's copy, flags off, run the recipe's flags for a few steps from
    the same seed and must leave the same model, TailCode and report;
  - the copy with --tau-cycle and its upper temperature set to the recipe's (a scratch copy with TAU_MAX = 0.1) must
    leave the same model too: the flag's wiring adds nothing but the temperature;
  - the copy with --tau-cycle 4 (TAU_MAX 1.0) must train, evaluate at step 0 as the original does, and leave a
    different model (the temperature reaches the loss); its run loads through code_audit.load_run with the copy
    imported as warm, as the export loads it.

  python check_copy.py ORIGINAL_WARM SOURCE_BANK WORKDIR [--steps 6]

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. (the copy's
folder is put first for the load check).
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
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # out/burden_feasibility_20261102
ORIGINAL = "69506dc92387"
SIZES = {"train": 64, "val": 32}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def stand_in(source, out):
    """The first subjects of a synthetic bank, every file warm.py --real --residual --t1key t1_04 reads."""
    out.mkdir(parents=True, exist_ok=True)
    for split, n in SIZES.items():
        for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
            np.save(out / f"{split}_{key}.npy", np.asarray(np.load(source / f"{split}_{key}.npy", mmap_mode="r")[:n]))
    return out


def train(script, bank, out, steps, extra=()):
    flags = ["--pool", "tail", "--t1key", "t1_04", "--real", "--residual", "--jitter", "3", "--rotate", "3",
             "--patch-weight", "0", "--contrastive-loss-type", "infonce", "--predict-weight", "1", "--content-units",
             "20", "--code-batches", "500", "--code-neighbours", "31", "--seed", "42", "--device", "cpu", *extra]
    cmd = [sys.executable, str(script), str(bank), str(out), "cold", str(steps), str(steps // 2), *flags]
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONWARNINGS="ignore")
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    text = log.read_text()
    if done.returncode != 0 or "DONE" not in text:
        raise SystemExit(f"{script} {' '.join(extra)} failed (log {log}):\n" + text[-3000:])
    return text


def same_state(a, b):
    """Every tensor of two saved states, exactly."""
    sa, sb = torch.load(a / "model.pt", map_location="cpu"), torch.load(b / "model.pt", map_location="cpu")
    gaps = {}
    for part in ("model", "pool"):
        for k in sa[part]:
            x, y = sa[part][k], sb[part][k]
            gaps[f"{part}.{k}"] = 0.0 if torch.equal(x, y) else float((x.double() - y.double()).abs().max())
    for k, v in sa["predict"]["decoders"].items():
        y = sb["predict"]["decoders"][k]
        gaps[f"predict.{k}"] = 0.0 if torch.equal(v, y) else float((v.double() - y.double()).abs().max())
    return gaps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--steps", type=int, default=6)
    a = p.parse_args()
    if sha(a.original) != ORIGINAL:
        raise SystemExit(f"{a.original} is not the cluster's warm.py {ORIGINAL}")
    if a.work.exists():
        shutil.rmtree(a.work)
    bank = stand_in(a.source, a.work / "bank")
    orig_dir = a.work / "original"  # the original reads reference/flags.txt beside itself
    (orig_dir / "reference").mkdir(parents=True)
    shutil.copy(a.original, orig_dir / "warm.py")
    shutil.copy(ROOT / "reference" / "flags.txt", orig_dir / "reference" / "flags.txt")
    copy = HERE / "warm.py"
    print("copy", sha(copy), "original", sha(orig_dir / "warm.py"), flush=True)

    def history(run):
        return json.loads((a.work / run / "report.json").read_text())["history"]

    train(orig_dir / "warm.py", bank, a.work / "run_original", a.steps)
    log_copy = train(copy, bank, a.work / "run_copy", a.steps)
    gaps = same_state(a.work / "run_original", a.work / "run_copy")
    worst = max(gaps.values())
    same_report = json.dumps(history("run_original"), sort_keys=True) == json.dumps(history("run_copy"), sort_keys=True)
    print(f"flags off: {len(gaps)} tensors, largest difference {worst:.3g}; reports {'equal' if same_report else 'DIFFER'}",
          flush=True)
    ok_off = worst == 0.0 and same_report and "temperature cycle" not in log_copy

    flat_dir = a.work / "flat"  # TAU_MAX at the recipe's 0.1: the cycle is flat
    (flat_dir / "reference").mkdir(parents=True)
    text = copy.read_text()
    assert text.count("TAU_MAX = 1.0") == 1
    (flat_dir / "warm.py").write_text(text.replace("TAU_MAX = 1.0", "TAU_MAX = 0.1"))
    shutil.copy(ROOT / "reference" / "flags.txt", flat_dir / "reference" / "flags.txt")
    log_flat = train(flat_dir / "warm.py", bank, a.work / "run_flat", a.steps, ["--tau-cycle", "4"])
    gaps = same_state(a.work / "run_original", a.work / "run_flat")
    worst_flat = max(gaps.values())
    ok_flat = worst_flat == 0.0 and "temperature cycle: 0.1" in log_flat
    print(f"flat cycle (TAU_MAX 0.1): largest difference from the original {worst_flat:.3g}", flush=True)

    log_cyc = train(copy, bank, a.work / "run_cycle", a.steps, ["--tau-cycle", "4"])
    gaps = same_state(a.work / "run_original", a.work / "run_cycle")
    worst_cyc = max(gaps.values())
    h0, h1 = history("run_original")[0], history("run_cycle")[0]
    same_start = json.dumps(h0, sort_keys=True) == json.dumps(h1, sort_keys=True)
    ok_cyc = "temperature cycle: 1.0" in log_cyc and worst_cyc > 0 and same_start
    print(f"cycle (TAU_MAX 1.0, period 4): ran; largest difference from the original {worst_cyc:.3g}; step-0 evaluation "
          f"{'equal' if same_start else 'DIFFERS'}", flush=True)

    sys.path.insert(0, str(HERE))
    import code_audit  # imports warm: the copy, first on the path, as in the export job

    assert Path(code_audit.warm.__file__).resolve() == copy.resolve(), code_audit.warm.__file__
    _, model, pool, _, step = code_audit.load_run(a.work / "run_cycle", "cpu")
    bank_t = code_audit.warm.Bank(str(bank), "val", "t1_04", 8, True, real=True)
    codes = code_audit.warm.features(model, bank_t, "cpu", pool=pool)["code"]
    ok_load = step == a.steps and all(np.isfinite(c).all() and c.shape == (8, 20) for c in codes)
    print("cycle run loads through code_audit.load_run:", ok_load, flush=True)
    verdict = ok_off and ok_flat and ok_cyc and ok_load
    print("CHECK COPY", "PASSES" if verdict else "FAILS", flush=True)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
