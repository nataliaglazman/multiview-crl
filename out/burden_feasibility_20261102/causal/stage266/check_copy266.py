"""Stage 266's copy and export check (rules in causal/stage266/NOTES.md), on the PC, CPU only, on a synthetic stand-in
bank (no ADNI data): the first 64 training and 32 validation subjects of bank_causal_nofield_fixedpos at 64^3, their
residuals and the bank's PCA basis files, with made-up subject IDs.

  - Augmentation off: stage 228's copy (9a37181e57fe) and this copy, run with E512's flags (stage 251's job_train.sh)
    from the same seed for a few steps, leave the same weights to the last bit and the same report history. The same
    with the moderate arm's moves (--jitter 5 --rotate 8) and no intensity flag.
  - Augmentation on (each arm's flags read from job_train.sh, --t1key changed to the stand-in's): the run trains, logs a
    passing residual check and the augmentation line, and differs from the run with the same moves and no intensity
    change. An instrumented run counts the augmenter's calls (one per training step, none in evaluations or rebuilds),
    checks that the trainer's jitter() moves exactly the augmenter's output at every step, that every step changes the
    scan, and that the network starts from E512's untrained weights.
  - Refused: an --aug flag without --backbone ae, and a negative value.
  - Export: job_train.sh's export commands (stage 228's export228.py with its warm.py, the cluster's adni_width.py
    04369a9e05ec) on the moderate run and its mid-run checkpoint give finite 512-unit codes equal to the trained encoders
    applied to the clean scans.

  ~/miniconda3/envs/monai_env/bin/python causal/stage266/check_copy266.py SOURCE_BANK ADNI_WIDTH_CLUSTER WORKDIR

Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. (each run sets its own trainer path).
Writes check_copy266.txt beside this file.
"""

import argparse
import hashlib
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
ROOT = HERE.parents[3]  # the repo root
D = HERE.parents[1]  # out/burden_feasibility_20261102
STAGE228 = HERE.parent / "stage228"
STAGE251 = HERE.parent / "stage251"
WARM228, EXPORT228, WIDTH = "9a37181e57fe", "e39d2e2c8bc3", "04369a9e05ec"
SIZES = {"train": 64, "val": 32}
UNITS, EDGE, STEPS = 512, 64, 6
THREADS = "4"

DRIVER = r"""
import json, os, sys
sys.path.insert(0, os.environ["STAGE266"])
import augment266, torch, warm
assert warm.__file__ == os.path.join(os.environ["STAGE266"], "warm.py"), warm.__file__
calls = {"aug": 0, "changed": 0, "jitter": 0, "jitter_moves_aug_output": 0, "rows": [], "channels": []}
last = {}
original_call = augment266.Augmenter.__call__
def call(self, x):
    out = original_call(self, x)
    calls["aug"] += 1
    calls["changed"] += int(float((out[:, 0] - x[:, 0]).abs().max()) > 1e-3)
    calls["rows"].append(len(x))
    calls["channels"].append(int(x.shape[1]))
    last["out"] = out
    return out
augment266.Augmenter.__call__ = call
original_jitter = warm.jitter
def jitter(x, *args, **kwargs):
    calls["jitter"] += 1
    if last.get("out") is x:
        calls["jitter_moves_aug_output"] += 1
        last.pop("out")
    return original_jitter(x, *args, **kwargs)
warm.jitter = jitter
sys.argv = [warm.__file__] + sys.argv[1:]
try:
    warm.main()
finally:
    with open(os.environ["CHECK_OUT"], "w") as f:
        json.dump(calls, f)
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def stand_in(source, out):
    """The first subjects of a synthetic bank: every file warm.py --real --residual --t1key t1_04 and the export read,
    the PCA basis files, validation linked as test, and made-up IDs."""
    out.mkdir(parents=True, exist_ok=True)
    for split, n in SIZES.items():
        for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
            np.save(out / f"{split}_{key}.npy", np.asarray(np.load(source / f"{split}_{key}.npy", mmap_mode="r")[:n]))
    for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
        shutil.copy(out / f"val_{key}.npy", out / f"test_{key}.npy")
    for key in ("t1_04", "flair"):
        shutil.copy(source / f"basis_{key}.npz", out / f"basis_{key}.npz")
    for split in ("train", "val", "test"):
        n = np.load(out / f"{split}_t1_04.npy", mmap_mode="r").shape[0]
        np.save(out / f"{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))
    return out


def flags_251():
    """Stage 251's job_train.sh COMMON (E512's flags), --t1key changed to the stand-in's."""
    job = (STAGE251 / "job_train.sh").read_text()
    common = re.search(r"^COMMON=\((.*?)\)$", job, flags=re.M | re.S)[1].split()
    common[common.index("--t1key") + 1] = "t1_04"
    return common


def flags_266():
    """This stage's job_train.sh COMMON and each arm's EXTRA, --t1key changed to the stand-in's."""
    job = (HERE / "job_train.sh").read_text()
    common = re.search(r"^COMMON=\((.*?)\)$", job, flags=re.M | re.S)[1].split()
    common[common.index("--t1key") + 1] = "t1_04"
    extra = {arm: flags.split() for arm, flags in re.findall(r"^\s+([MS])\) EXTRA=\((.*?)\);", job, flags=re.M)}
    return common, extra


def env_for(trainer_dir, width_dir=None):
    path = [str(trainer_dir)] + ([str(width_dir)] if width_dir else []) + [
        str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
    return dict(os.environ, PYTHONPATH=":".join(path), OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
                PYTHONWARNINGS="ignore", CUDA_VISIBLE_DEVICES="", STAGE266=str(HERE))


def train(script, trainer_dir, bank, out, flags, extra_env=None):
    cmd = [sys.executable, str(script), str(bank), str(out), "cold", str(STEPS), str(STEPS // 2), *flags,
           "--seed", "42", "--device", "cpu"]
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**env_for(trainer_dir), **(extra_env or {})},
                              cwd=ROOT)
    text = log.read_text()
    if done.returncode != 0 or "DONE" not in text:
        raise SystemExit(f"{script} {' '.join(flags)} failed (log {log}):\n" + text[-3000:])
    return text


def refused(bank, out, flags):
    cmd = [sys.executable, str(HERE / "warm.py"), str(bank), str(out), "cold", "2", "1", *flags, "--seed", "42",
           "--device", "cpu"]
    done = subprocess.run(cmd, capture_output=True, text=True, env=env_for(HERE), cwd=ROOT)
    return done.returncode != 0 and "--aug-" in (done.stderr + done.stdout) and not out.exists()


def largest_gap(a, b):
    """The largest difference over every tensor two saved states hold (inf if their keys or shapes differ)."""
    sa, sb = torch.load(a / "model.pt", map_location="cpu"), torch.load(b / "model.pt", map_location="cpu")
    pairs = [(sa[p], sb[p]) for p in ("model", "pool")]
    for extra in ("predict", "recon"):
        if (extra in sa) != (extra in sb):
            return float("inf")
        if extra in sa:
            pairs.append((sa[extra]["decoders"], sb[extra]["decoders"]))
    worst = 0.0
    for x, y in pairs:
        if set(x) != set(y):
            return float("inf")
        for k in x:
            if x[k].shape != y[k].shape:
                return float("inf")
            if not torch.equal(x[k], y[k]):
                worst = max(worst, float((x[k].double() - y[k].double()).abs().max()))
    return worst


def history(run):
    return json.loads((run / "report.json").read_text())["history"]


def export(run, out, width_dir):
    """job_train.sh's export command: stage 228's export228.py with its warm.py first on the path."""
    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, str(STAGE228 / "export228.py"), str(out), str(run)], capture_output=True,
                          text=True, env=env_for(STAGE228, width_dir), cwd=ROOT)
    if done.returncode != 0:
        raise SystemExit(f"export of {run} failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    return out / f"{run.name}.npz"


def direct_codes(warm, run, bank, checkpoint=None):
    """The trained encoders applied to the clean validation scans, view by view (``warm`` a trainer module: the
    architecture is stage 228's in both copies)."""
    _, model, pool, residual, _ = warm.load_ae_run(run, "cpu", trained=True)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state["model"])
        pool.load_state_dict(state["pool"])
    val = warm.Bank(str(bank), "val", "t1_04", None, residual, real=True)
    x = val.images(np.arange(len(val)), "cpu")
    n = len(val)
    with torch.no_grad():
        return [model.encoder.net(x[:n]).numpy(), model.encoder_v1.net(x[n:]).numpy()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("width", type=Path, help="the cluster's stage90/adni_width.py, copied")
    p.add_argument("work", type=Path)
    a = p.parse_args()
    if sha(STAGE228 / "warm.py") != WARM228 or sha(STAGE228 / "export228.py") != EXPORT228:
        raise SystemExit("stage 228's warm.py or export228.py is not the expected one")
    if sha(a.width) != WIDTH:
        raise SystemExit(f"{a.width} is not the cluster's adni_width.py {WIDTH}")
    if a.work.exists():
        shutil.rmtree(a.work)
    a.work.mkdir(parents=True)
    bank = stand_in(a.source, a.work / "bank")
    width_dir = a.work / "stage90"
    width_dir.mkdir()
    shutil.copy(a.width, width_dir / "adni_width.py")
    lines, ok = [], True

    def say(text):
        lines.append(text)
        print(text, flush=True)

    say(f"copy {sha(HERE / 'warm.py')} augment266 {sha(HERE / 'augment266.py')} job_train.sh {sha(HERE / 'job_train.sh')}"
        f" | stage 228's copy {WARM228} export228 {EXPORT228} adni_width (cluster) {WIDTH} | stand-in training rows "
        f"{SIZES['train']}, steps {STEPS}")
    e512 = flags_251()
    common, extra = flags_266()
    moves = [f for f in e512 if f not in ("--jitter", "--rotate", "3")]
    same = moves == common
    ok &= same
    say(f"this stage's COMMON is stage 251's E512 flags without their moves: {same}")
    say("arm flags: M " + " ".join(extra["M"]) + " | S " + " ".join(extra["S"]))

    # 1. Augmentation off: the copy equals stage 228's
    for label, flags in (("E512's flags", e512), ("the moderate arm's moves, no intensity",
                                                   common + ["--jitter", "5", "--rotate", "8"])):
        tag = "e512" if label.startswith("E512") else "moves"
        t228 = train(STAGE228 / "warm.py", STAGE228, bank, a.work / f"run228_{tag}", flags)
        t266 = train(HERE / "warm.py", HERE, bank, a.work / f"run266_{tag}", flags)
        gap = largest_gap(a.work / f"run228_{tag}", a.work / f"run266_{tag}")
        equal = history(a.work / f"run228_{tag}") == history(a.work / f"run266_{tag}")
        quiet = "augmentation per row" not in t266 and "residual recomputed" not in t266
        ok &= gap == 0.0 and equal and quiet
        say(f"off, {label}: largest difference from stage 228's copy {gap:.3g}; report history equal {equal}; no "
            f"augmentation lines {quiet}")

    # 2. Augmentation on: each arm trains, logs its checks and differs from the same moves without intensity
    sys.path.insert(0, str(STAGE228))
    import warm as warm228

    sys.path.remove(str(STAGE228))
    driver = a.work / "driver.py"
    driver.write_text(DRIVER)
    _, e0, _, _, _ = warm228.load_ae_run(a.work / "run228_e512", "cpu", trained=False)
    for arm in ("M", "S"):
        run = a.work / f"run266_{arm}"
        out = a.work / f"calls_{arm}.json"
        text = train(driver, HERE, bank, run, common + extra[arm], {"CHECK_OUT": str(out)})
        calls = json.loads(out.read_text())
        residual_line = re.search(r"^residual recomputed from each augmented scan: .* PASSES$", text, flags=re.M)
        aug_line = re.search(r"^augmentation per row: .*$", text, flags=re.M)
        counted = calls["aug"] == STEPS and calls["jitter_moves_aug_output"] == STEPS and calls["changed"] == STEPS
        shaped = set(calls["rows"]) == {64} and set(calls["channels"]) == {2}
        _, u0, _, _, _ = warm228.load_ae_run(run, "cpu", trained=False)
        s0, s1 = e0.state_dict(), u0.state_dict()
        start = set(s0) == set(s1) and all(torch.equal(s0[k], s1[k]) for k in s0)
        report = json.loads((run / "report.json").read_text())["args"]
        recorded = all(report[f"aug_{k}"] != "0.0" for k in ("gamma", "bias", "noise")) and (
            (report["aug_blur"] != "0.0") == (arm == "S"))
        ok &= bool(residual_line) and bool(aug_line) and counted and shaped and start and recorded
        say(f"on, arm {arm}: {residual_line[0] if residual_line else 'NO PASSING RESIDUAL LINE'}")
        say(f"on, arm {arm}: {aug_line[0] if aug_line else 'NO AUGMENTATION LINE'}")
        say(f"on, arm {arm}: augmenter calls {calls['aug']} in {STEPS} steps, each changing the scan "
            f"{calls['changed'] == STEPS}; jitter() moved the augmenter's output at {calls['jitter_moves_aug_output']} "
            f"of {STEPS} steps (jitter calls in all, evaluations included: {calls['jitter']}); batches of 64 rows and "
            f"2 channels {shaped}; starts from E512's untrained network {start}; flags in the report {recorded}")
    for arm, moves_only in (("M", ["--jitter", "5", "--rotate", "8"]), ("S", ["--jitter", "8", "--rotate", "15"])):
        if arm == "S":
            train(HERE / "warm.py", HERE, bank, a.work / "run266_moves_S", common + moves_only)
        base = a.work / ("run266_moves" if arm == "M" else "run266_moves_S")
        gap = largest_gap(base, a.work / f"run266_{arm}")
        ok &= gap > 0
        say(f"on, arm {arm}: largest difference from the same moves without intensity changes {gap:.3g} (must move)")

    # 3. Refusals
    r1 = refused(bank, a.work / "refused1", e512[:e512.index("--backbone")] + ["--aug-gamma", "0.3"])
    r2 = refused(bank, a.work / "refused2", common + ["--aug-noise", "-0.1"])
    ok &= r1 and r2
    say(f"refused: an --aug flag without --backbone ae {r1}; a negative value {r2}")

    # 4. Export, as job_train.sh does it, of the moderate run and its mid-run checkpoint
    run = a.work / "run266_M"
    final = export(run, a.work / "exports", width_dir)
    mid = a.work / "runs_mid" / f"{run.name}_step{STEPS // 2}"
    mid.mkdir(parents=True)
    shutil.copy(run / "report.json", mid / "report.json")
    shutil.copy(run / f"model_{STEPS // 2:05d}.pt", mid / "model.pt")
    middle = export(mid, a.work / "exports_mid", width_dir)
    for label, path, ckpt in (("final", final, None), ("mid-run", middle, run / f"model_{STEPS // 2:05d}.pt")):
        with np.load(path) as d:
            code = np.asarray(d["code_val"], dtype=np.float64)
            finite = all(np.isfinite(np.asarray(d[k], dtype=np.float64)).all() for k in d.files if k.startswith("code_"))
            ids = d["ids_val"].astype(str).tolist() == [f"standinval{i:03d}" for i in range(SIZES["val"])]
        want = np.stack(direct_codes(warm228, run, bank, ckpt))
        close = code.shape == (2, SIZES["val"], UNITS) and np.allclose(code, want, atol=1e-5, rtol=1e-4)
        ok &= finite and close and ids
        say(f"export, {label}: codes {code.shape}, finite {finite}; equal to the trained encoders on clean scans "
            f"{close} (largest difference {float(np.abs(code - want).max()):.2g}); IDs in order {ids}")

    say("CHECK COPY 266 " + ("PASSES" if ok else "FAILS"))
    (HERE / "check_copy266.txt").write_text("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
