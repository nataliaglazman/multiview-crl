"""Stage 222's build check (rules in causal/stage222/NOTES.md), on the PC, CPU only, on a synthetic stand-in bank (no
ADNI data). Stage 205's check_copy.py, adapted.
  - Flags off: the cluster's warm.py (69506dc92387) and the copy run the recipe's flags for a few steps from the same
    seed and must leave the same model, TailCode, prediction maps and report. --backbone recipe must change nothing.
  - Stage 206's R must be unchanged: --recon-weight auto with the copy and with stage 205's copy (74ad37258a12) leaves
    the same model, TailCode and decoders.
  - Arm A (--recon-only --predict-weight 0) and arm E (--backbone ae --predict-weight 0) must train: each network
    must move from its own untrained twin (the same seed's start), and for E nothing outside its encoders may move. A must log the held-out reconstruction loss at every evaluation and train nothing through the
    InfoNCE: its logged global term is detached, and its loss is the reconstruction term alone. E's code must be its
    encoders' linear maps (20 units, both views starting from the same weights).
  - Every arm's run must reload for export through export222.load (code_audit.load_run, or warm.load_ae_run for E)
    and give finite 20-unit codes, the gauge recomputed as adni_width's export does.

  ~/miniconda3/envs/monai_env/bin/python causal/stage222/check_copy.py ORIGINAL_WARM SOURCE_BANK WORKDIR [--steps 6]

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
STAGE205 = "74ad37258a12"
SIZES = {"train": 64, "val": 32}
RECIPE_PREDICT = ["--predict-weight", "1"]
NO_PREDICT = ["--predict-weight", "0"]
ARMS = {"A": NO_PREDICT + ["--recon-only"], "E": NO_PREDICT + ["--backbone", "ae"]}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def stand_in(source, out):
    """The first subjects of a synthetic bank, every file warm.py --real --residual --t1key t1_04 reads."""
    out.mkdir(parents=True, exist_ok=True)
    for split, n in SIZES.items():
        for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
            np.save(out / f"{split}_{key}.npy", np.asarray(np.load(source / f"{split}_{key}.npy", mmap_mode="r")[:n]))
    return out


def train(script, bank, out, steps, extra=(), predict=RECIPE_PREDICT):
    flags = ["--pool", "tail", "--t1key", "t1_04", "--real", "--residual", "--jitter", "3", "--rotate", "3",
             "--patch-weight", "0", "--contrastive-loss-type", "infonce", *predict, "--content-units",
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


def largest_gap(a, b, parts=("model", "pool")):
    """The largest difference over every tensor two saved states hold (inf if their keys or shapes differ)."""
    sa, sb = torch.load(a / "model.pt", map_location="cpu"), torch.load(b / "model.pt", map_location="cpu")
    pairs = [(sa[p], sb[p]) for p in parts]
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
    previous = HERE.parent / "stage205" / "warm.py"
    if sha(previous) != STAGE205:
        raise SystemExit(f"{previous} is not stage 205's copy {STAGE205}")
    if a.work.exists():
        shutil.rmtree(a.work)
    bank = stand_in(a.source, a.work / "bank")
    copies = {}
    for name, script in (("original", a.original), ("stage205", previous)):  # each reads reference/flags.txt beside it
        folder = a.work / name
        (folder / "reference").mkdir(parents=True)
        shutil.copy(script, folder / "warm.py")
        shutil.copy(ROOT / "reference" / "flags.txt", folder / "reference" / "flags.txt")
        copies[name] = folder / "warm.py"
    print("copy", sha(copy), "original", sha(copies["original"]), "stage205", sha(copies["stage205"]), flush=True)

    def history(run):
        return json.loads((a.work / run / "report.json").read_text())["history"]

    train(copies["original"], bank, a.work / "run_original", a.steps)
    train(copy, bank, a.work / "run_copy", a.steps)
    worst = largest_gap(a.work / "run_original", a.work / "run_copy")
    same = json.dumps(history("run_original"), sort_keys=True) == json.dumps(history("run_copy"), sort_keys=True)
    ok = worst == 0.0 and same
    print(f"flags off: largest difference {worst:.3g}; reports {'equal' if same else 'DIFFER'}", flush=True)

    train(copy, bank, a.work / "run_recipe", a.steps, ["--backbone", "recipe"])
    gap = largest_gap(a.work / "run_original", a.work / "run_recipe")
    ok &= gap == 0.0
    print(f"neutral --backbone recipe: largest difference from the original {gap:.3g}", flush=True)

    train(copies["stage205"], bank, a.work / "run_R205", a.steps, ["--recon-weight", "auto"])
    train(copy, bank, a.work / "run_R", a.steps, ["--recon-weight", "auto"])
    gap = largest_gap(a.work / "run_R205", a.work / "run_R")
    same = json.dumps(history("run_R205"), sort_keys=True) == json.dumps(history("run_R"), sort_keys=True)
    ok &= gap == 0.0 and same
    print(f"stage 206's R (--recon-weight auto): largest difference from stage 205's copy {gap:.3g}; reports "
          f"{'equal' if same else 'DIFFER'}", flush=True)

    sys.path.insert(0, str(HERE))
    import code_audit
    import export222  # imports warm: the copy, first on the path, as in the export job

    assert Path(code_audit.warm.__file__).resolve() == copy.resolve(), code_audit.warm.__file__
    assert code_audit.warm is export222.warm
    warm = export222.warm
    for arm, extra in ARMS.items():
        log = train(copy, bank, a.work / f"run_{arm}", a.steps, extra, predict=())
        state = torch.load(a.work / f"run_{arm}" / "model.pt", map_location="cpu")
        if arm == "A":
            # compared with its own untrained twin (code_audit.load_run at the run's seed): the network must move
            _, untrained, _, _, _ = export222.load(a.work / "run_A", "cpu", trained=False)
            s0, s1 = untrained.state_dict(), state["model"]
            gap = float("inf") if set(s0) != set(s1) else max(
                float((s1[k].double() - s0[k].double()).abs().max()) for k in s1)
            rows = history(f"run_{arm}")
            logged = [r.get("heldout_recon") for r in rows]
            extra_ok = (
                "reconstruction only" in log and "recon" in state and state["recon"]["weight"] == 1.0
                and all(v is not None and np.isfinite(v) for v in logged) and len(logged) == 3
                and "predict" not in state
            )
            detail = f"held-out reconstruction loss logged {[round(v, 5) for v in logged]}"
        else:
            # E has no TailCode, so it is compared with its own untrained twin (load_ae_run at the run's seed, which
            # is E's start exactly): its encoders must move, and nothing else in the network may
            _, untrained, _, _, _ = warm.load_ae_run(a.work / "run_E", "cpu", trained=False)
            s0, s1 = untrained.state_dict(), state["model"]
            ours = ("encoder.net.", "encoder_v1.net.")
            gap = max(float((s1[k].double() - s0[k].double()).abs().max()) for k in s1 if k.startswith(ours))
            rest = set(s0) == set(s1) and all(torch.equal(s0[k], s1[k]) for k in s1 if not k.startswith(ours))
            enc = {k: v for k, v in state["model"].items() if k.startswith("encoder.net.")}
            enc1 = {k: v for k, v in state["model"].items() if k.startswith("encoder_v1.net.")}
            extra_ok = (
                "backbone: stage 157's autoencoder encoder per view" in log
                and len(enc) == 10 and len(enc1) == 10
                and enc["encoder.net.9.weight"].shape == (20, 64 * 4**3)
                and set(state["pool"]) == {"keep", "gauges.0.mean", "gauges.0.var", "gauges.1.mean", "gauges.1.var"}
                and "predict" not in state and "recon" not in state and rest
            )
            detail = (f"encoder tensors {len(enc)} + {len(enc1)}, linear map {tuple(enc['encoder.net.9.weight'].shape)}; "
                      f"the rest of the network untouched {rest}")
        report, model, pool, residual, step = export222.load(a.work / f"run_{arm}", "cpu")
        bank_t = warm.Bank(str(bank), "val", "t1_04", 8, True, real=True)
        bank_train = warm.Bank(str(bank), "train", "t1_04", None, True, real=True)
        pool = warm.recalibrated_pool(model, pool, bank_train, "cpu")
        codes = warm.features(model, bank_t, "cpu", pool=pool)["code"]
        loads = step == a.steps and all(np.isfinite(c).all() and c.shape == (8, 20) for c in codes)
        trains = gap > 0
        if arm == "E":  # the exported code is each view's linear map output
            x = bank_t.images(np.arange(4), "cpu")
            with torch.no_grad():
                h = model._encode(x, 2, None)
                direct = torch.cat([model.encoder.net(x[:4]), model.encoder_v1.net(x[4:])])
            extra_ok &= bool(torch.allclose(pool(h), direct))
        ok &= trains and loads and extra_ok
        print(f"arm {arm} {' '.join(extra)}: trains (difference {gap:.3g}) {trains}; reloads for export {loads}; "
              f"{detail}; checks {extra_ok}", flush=True)

    # E's two encoders start from the same weights: its untrained twin
    _, model0, _, _, _ = warm.load_ae_run(a.work / "run_E", "cpu", trained=False)
    first = {k[len("encoder."):]: v for k, v in model0.state_dict().items() if k.startswith("encoder.net.")}
    second = {k[len("encoder_v1."):]: v for k, v in model0.state_dict().items() if k.startswith("encoder_v1.net.")}
    twins = set(first) == set(second) and all(torch.equal(first[k], second[k]) for k in first)
    ok &= twins
    print(f"arm E: both views' encoders start from the same weights {twins}", flush=True)

    # A trains nothing through the InfoNCE: another temperature changes only that term, so A's model must not move
    train(copy, bank, a.work / "run_A_tau", a.steps, ARMS["A"] + ["--tau", "0.3"], predict=())
    gap = largest_gap(a.work / "run_A", a.work / "run_A_tau")
    ok &= gap == 0.0
    print(f"arm A with --tau 0.3: largest difference from arm A {gap:.3g} (0: the InfoNCE trains nothing)", flush=True)
    print("CHECK COPY", "PASSES" if ok else "FAILS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
