"""Stage 201's build check (rules in causal/stage201/NOTES.md), on the PC, CPU only, on a synthetic stand-in bank (no
ADNI data): the cluster's warm.py (69506dc92387) and this stage's copy, both flags off, run the recipe's flags for a few
steps from the same seed and must leave the same model, TailCode and report. Then the copy runs --imix and
--linear-head, and the linear head's run is loaded through code_audit.load_run with the copy imported as warm, as the
export loads it.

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

    train(orig_dir / "warm.py", bank, a.work / "run_original", a.steps)
    log_copy = train(copy, bank, a.work / "run_copy", a.steps)
    gaps = same_state(a.work / "run_original", a.work / "run_copy")
    worst = max(gaps.values())
    hist = [json.loads((a.work / r / "report.json").read_text())["history"] for r in ("run_original", "run_copy")]
    same_report = json.dumps(hist[0], sort_keys=True) == json.dumps(hist[1], sort_keys=True)
    print(f"flags off: {len(gaps)} tensors, largest difference {worst:.3g}; reports {'equal' if same_report else 'DIFFER'}",
          flush=True)
    ok_off = worst == 0.0 and same_report and "i-Mix" not in log_copy and "linear head" not in log_copy

    log_mix = train(copy, bank, a.work / "run_imix", a.steps, ["--imix"])
    report = json.loads((a.work / "run_imix" / "report.json").read_text())
    ok_mix = "i-Mix:" in log_mix and np.isfinite(report["history"][-1]["heldout"]["heldout_loss"])
    print("imix ran:", ok_mix, flush=True)

    log_lin = train(copy, bank, a.work / "run_linear", a.steps, ["--linear-head"])
    state = torch.load(a.work / "run_linear" / "model.pt", map_location="cpu")
    ok_lin = "linear head:" in log_lin and "head.weight" in state["pool"] and "head.0.weight" not in state["pool"]
    sys.path.insert(0, str(HERE))
    import code_audit  # imports warm: the copy, first on the path, as in the export job

    assert Path(code_audit.warm.__file__).resolve() == copy.resolve(), code_audit.warm.__file__
    _, model, pool, _, step = code_audit.load_run(a.work / "run_linear", "cpu")
    ok_load = isinstance(pool.head, torch.nn.Linear) and step == a.steps
    bank_t = code_audit.warm.Bank(str(bank), "val", "t1_04", 8, True, real=True)
    codes = code_audit.warm.features(model, bank_t, "cpu", pool=pool)["code"]
    ok_load = ok_load and all(np.isfinite(c).all() and c.shape == (8, 20) for c in codes)
    print("linear head ran:", ok_lin, "| loads through code_audit.load_run:", ok_load, flush=True)
    verdict = ok_off and ok_mix and ok_lin and ok_load
    print("CHECK COPY", "PASSES" if verdict else "FAILS", flush=True)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
