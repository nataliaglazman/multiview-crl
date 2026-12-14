"""Stages 205 and 206's build check (rules in each stage's NOTES.md), on the PC, CPU only, on a synthetic stand-in
bank (no ADNI data). One copy of warm.py serves both stages (stage206/warm.py is the same file).
  - Flags off: the cluster's warm.py (69506dc92387) and the copy run the recipe's flags for a few steps from the same
    seed and must leave the same model, TailCode, prediction maps and report.
  - Neutral settings must change nothing: --backbone-scale 1, --weight-decay 0.01 (AdamW's default), --head-dropout 0.
  - Each arm's setting must train and leave a different model: N (--backbone-scale 0.5), W (--weight-decay 0.1),
    D (--head-dropout 0.2), R (--recon-weight auto, its weight logged and its decoders saved).
  - Every arm's run must reload for export: through export205's patch and code_audit.load_run with the copy imported
    as warm, giving finite 20-unit codes.

  python check_copy.py ORIGINAL_WARM SOURCE_BANK WORKDIR [--steps 6]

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
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # out/burden_feasibility_20261102
ORIGINAL = "69506dc92387"
SIZES = {"train": 64, "val": 32}
NEUTRAL = {"scale 1": ["--backbone-scale", "1"], "decay .01": ["--weight-decay", "0.01"],
           "dropout 0": ["--head-dropout", "0"]}
ARMS = {"N": ["--backbone-scale", "0.5"], "W": ["--weight-decay", "0.1"], "D": ["--head-dropout", "0.2"],
        "R": ["--recon-weight", "auto"]}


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


def largest_gap(a, b):
    """The largest difference over every tensor two saved states share (inf if their shapes differ)."""
    sa, sb = torch.load(a / "model.pt", map_location="cpu"), torch.load(b / "model.pt", map_location="cpu")
    worst = 0.0
    for part in ("model", "pool"):
        if set(sa[part]) != set(sb[part]):
            return float("inf")
        for k in sa[part]:
            x, y = sa[part][k], sb[part][k]
            if x.shape != y.shape:
                return float("inf")
            if not torch.equal(x, y):
                worst = max(worst, float((x.double() - y.double()).abs().max()))
    for k, v in sa["predict"]["decoders"].items():
        y = sb["predict"]["decoders"][k]
        if v.shape != y.shape:
            return float("inf")
        if not torch.equal(v, y):
            worst = max(worst, float((v.double() - y.double()).abs().max()))
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--steps", type=int, default=6)
    a = p.parse_args()
    if sha(a.original) != ORIGINAL:
        raise SystemExit(f"{a.original} is not the cluster's warm.py {ORIGINAL}")
    copy = HERE / "warm.py"
    if sha(copy) != sha(HERE.parent / "stage206" / "warm.py"):
        raise SystemExit("stage205/warm.py and stage206/warm.py differ")
    if a.work.exists():
        shutil.rmtree(a.work)
    bank = stand_in(a.source, a.work / "bank")
    orig_dir = a.work / "original"  # the original reads reference/flags.txt beside itself
    (orig_dir / "reference").mkdir(parents=True)
    shutil.copy(a.original, orig_dir / "warm.py")
    shutil.copy(ROOT / "reference" / "flags.txt", orig_dir / "reference" / "flags.txt")
    print("copy", sha(copy), "original", sha(orig_dir / "warm.py"), flush=True)

    def history(run):
        return json.loads((a.work / run / "report.json").read_text())["history"]

    train(orig_dir / "warm.py", bank, a.work / "run_original", a.steps)
    train(copy, bank, a.work / "run_copy", a.steps)
    worst = largest_gap(a.work / "run_original", a.work / "run_copy")
    same = json.dumps(history("run_original"), sort_keys=True) == json.dumps(history("run_copy"), sort_keys=True)
    ok = worst == 0.0 and same
    print(f"flags off: largest difference {worst:.3g}; reports {'equal' if same else 'DIFFER'}", flush=True)

    for name, extra in NEUTRAL.items():
        run = "run_" + name.replace(" ", "_").replace(".", "")
        train(copy, bank, a.work / run, a.steps, extra)
        gap = largest_gap(a.work / "run_original", a.work / run)
        ok &= gap == 0.0
        print(f"neutral {name}: largest difference from the original {gap:.3g}", flush=True)

    sys.path.insert(0, str(HERE))
    import export205  # imports warm: the copy, first on the path, as in the export job
    import code_audit

    assert Path(code_audit.warm.__file__).resolve() == copy.resolve(), code_audit.warm.__file__
    original_run_args, original_channels = export205.warm.run_args, export205.warm.TAIL_CHANNELS
    for arm, extra in ARMS.items():
        log = train(copy, bank, a.work / f"run_{arm}", a.steps, extra)
        gap = largest_gap(a.work / "run_original", a.work / f"run_{arm}")
        state = torch.load(a.work / f"run_{arm}" / "model.pt", map_location="cpu")
        extra_ok = True
        if arm == "R":
            extra_ok = "reconstruction weight set at step 1" in log and "recon" in state and state["recon"]["weight"] > 0
        export205.warm.run_args, export205.warm.TAIL_CHANNELS = original_run_args, original_channels
        scale = export205.scale_of(a.work / f"run_{arm}")
        if scale is not None:
            export205.patch(scale)
        _, model, pool, _, step = code_audit.load_run(a.work / f"run_{arm}", "cpu")
        bank_t = code_audit.warm.Bank(str(bank), "val", "t1_04", 8, True, real=True)
        codes = code_audit.warm.features(model, bank_t, "cpu", pool=pool)["code"]
        loads = step == a.steps and all(np.isfinite(c).all() and c.shape == (8, 20) for c in codes)
        trains = gap > 0
        ok &= trains and loads and extra_ok
        print(f"arm {arm} {' '.join(extra)}: trains (difference {gap:.3g}) {trains}; reloads for export {loads}"
              + ("" if arm != "R" else f"; weight logged and decoders saved {extra_ok}"), flush=True)
    print("CHECK COPY", "PASSES" if ok else "FAILS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
