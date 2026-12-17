"""Stage 228's build check (rules in causal/stage228/NOTES.md), on the PC, CPU only, on a synthetic stand-in bank (no
ADNI data). Stage 222's check_copy.py, adapted.
  - Unchanged where unused: stage 222's copy (1ce1815b5411) and this copy run the recipe's flags, stage 222's A and
    stage 222's E for a few steps from the same seed and must leave the same model, pool, decoders and report.
  - Arms P (--backbone ae --recon-only), P-J (P with --jitter 0 --rotate 0) and P-Q (P without --residual) must train:
    the encoders move from their untrained twin (warm.load_ae_run at the run's seed), nothing else in the network moves,
    the reconstruction decoders are saved at weight 1, the held-out reconstruction loss is logged at every evaluation,
    and P-Q's encoders read one channel. P starts where E starts (the same untrained network).
  - P trains nothing through the InfoNCE: with the global InfoNCE scaled by 3 (a wrapper; --backbone ae refuses --tau),
    P equals P exactly, while E (the control) moves.
  - Every arm reloads for export through export228.load and gives finite 20-unit codes equal to its encoders' linear
    map outputs, the gauge recomputed as adni_width's export does.

  ~/miniconda3/envs/monai_env/bin/python causal/stage228/check_copy.py SOURCE_BANK WORKDIR [--steps 6]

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
STAGE222 = "1ce1815b5411"
SIZES = {"train": 64, "val": 32}
NO_PREDICT = ["--predict-weight", "0"]
RECIPE = ["--predict-weight", "1"]
P = NO_PREDICT + ["--backbone", "ae", "--recon-only"]
ARMS = {  # arm: (extra flags, moves, residual)
    "P": (P, True, True),
    "PJ": (P, False, True),
    "PQ": (P, True, False),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def stand_in(source, out):
    """The first subjects of a synthetic bank, every file warm.py --real --residual --t1key t1_04 reads."""
    out.mkdir(parents=True, exist_ok=True)
    for split, n in SIZES.items():
        for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
            np.save(out / f"{split}_{key}.npy", np.asarray(np.load(source / f"{split}_{key}.npy", mmap_mode="r")[:n]))
    return out


def train(script, bank, out, steps, extra=(), moves=True, residual=True):
    flags = ["--pool", "tail", "--t1key", "t1_04", "--real", *(["--residual"] if residual else []),
             "--jitter", "3" if moves else "0", "--rotate", "3" if moves else "0",
             "--patch-weight", "0", "--contrastive-loss-type", "infonce", "--content-units",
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
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--steps", type=int, default=6)
    a = p.parse_args()
    copy = HERE / "warm.py"
    previous = HERE.parent / "stage222" / "warm.py"
    if sha(previous) != STAGE222:
        raise SystemExit(f"{previous} is not stage 222's copy {STAGE222}")
    if a.work.exists():
        shutil.rmtree(a.work)
    bank = stand_in(a.source, a.work / "bank")
    folder = a.work / "stage222"  # it reads reference/flags.txt beside it
    (folder / "reference").mkdir(parents=True)
    shutil.copy(previous, folder / "warm.py")
    shutil.copy(ROOT / "reference" / "flags.txt", folder / "reference" / "flags.txt")
    old = folder / "warm.py"
    print("copy", sha(copy), "stage222", sha(old), flush=True)

    def history(run):
        return json.loads((a.work / run / "report.json").read_text())["history"]

    ok = True
    for name, extra in (("recipe", RECIPE), ("A", NO_PREDICT + ["--recon-only"]), ("E", NO_PREDICT + ["--backbone", "ae"])):
        train(old, bank, a.work / f"run_{name}222", a.steps, extra)
        train(copy, bank, a.work / f"run_{name}", a.steps, extra)
        gap = largest_gap(a.work / f"run_{name}222", a.work / f"run_{name}")
        same = json.dumps(history(f"run_{name}222"), sort_keys=True) == json.dumps(history(f"run_{name}"), sort_keys=True)
        ok &= gap == 0.0 and same
        print(f"{name} ({' '.join(extra)}): largest difference from stage 222's copy {gap:.3g}; reports "
              f"{'equal' if same else 'DIFFER'}", flush=True)

    sys.path.insert(0, str(HERE))
    import code_audit
    import export228  # imports warm: the copy, first on the path, as in the export job

    assert Path(code_audit.warm.__file__).resolve() == copy.resolve(), code_audit.warm.__file__
    assert code_audit.warm is export228.warm
    warm = export228.warm
    ours = ("encoder.net.", "encoder_v1.net.")
    for arm, (extra, moves, residual) in ARMS.items():
        log = train(copy, bank, a.work / f"run_{arm}", a.steps, extra, moves, residual)
        state = torch.load(a.work / f"run_{arm}" / "model.pt", map_location="cpu")
        report0, untrained, _, residual0, _ = warm.load_ae_run(a.work / f"run_{arm}", "cpu", trained=False)
        s0, s1 = untrained.state_dict(), state["model"]
        gap = max(float((s1[k].double() - s0[k].double()).abs().max()) for k in s1 if k.startswith(ours))
        rest = set(s0) == set(s1) and all(torch.equal(s0[k], s1[k]) for k in s1 if not k.startswith(ours))
        args = report0["args"]
        logged = [r.get("heldout_recon") for r in history(f"run_{arm}")]
        channels = 2 if residual else 1
        first = state["model"]["encoder.net.0.weight"]
        extra_ok = (
            "reconstruction only" in log and "backbone: stage 157's autoencoder encoder per view" in log
            and "recon" in state and state["recon"]["weight"] == 1.0 and "predict" not in state
            and all(v is not None and np.isfinite(v) for v in logged) and len(logged) == 3
            and first.shape[1] == channels and residual0 == residual
            and float(args["jitter"]) == (3.0 if moves else 0.0) and float(args["rotate"]) == (3.0 if moves else 0.0)
            and state["model"]["encoder.net.9.weight"].shape == (20, 64 * 4**3) and rest
        )
        report, model, pool, residual1, step = export228.load(a.work / f"run_{arm}", "cpu")
        bank_t = warm.Bank(str(bank), "val", "t1_04", 8, residual, real=True)
        bank_train = warm.Bank(str(bank), "train", "t1_04", None, residual, real=True)
        pool = warm.recalibrated_pool(model, pool, bank_train, "cpu")
        codes = warm.features(model, bank_t, "cpu", pool=pool)["code"]
        loads = step == a.steps and all(np.isfinite(c).all() and c.shape == (8, 20) for c in codes)
        x = bank_t.images(np.arange(4), "cpu")
        with torch.no_grad():
            direct = torch.cat([model.encoder.net(x[:4]), model.encoder_v1.net(x[4:])])
            extra_ok &= bool(torch.allclose(pool(model._encode(x, 2, None)), direct)) and x.shape[1] == channels
        trains = gap > 0
        ok &= trains and loads and extra_ok
        print(f"arm {arm} (moves {moves}, residual {residual}): encoders move (difference {gap:.3g}) {trains}; the rest "
              f"of the network untouched {rest}; reloads for export {loads}; input channels {first.shape[1]}; held-out "
              f"reconstruction logged {[round(v, 5) for v in logged]}; checks {extra_ok}", flush=True)

    # P starts where E starts: the same untrained network at the same seed
    _, p0, _, _, _ = warm.load_ae_run(a.work / "run_P", "cpu", trained=False)
    _, e0, _, _, _ = warm.load_ae_run(a.work / "run_E", "cpu", trained=False)
    sp, se = p0.state_dict(), e0.state_dict()
    start = set(sp) == set(se) and all(torch.equal(sp[k], se[k]) for k in sp)
    ok &= start
    print(f"arm P starts from E's untrained network {start}", flush=True)

    # P trains nothing through the InfoNCE. --backbone ae refuses --tau (stage 222's test for A), so the copy is run
    # through a wrapper that scales the global InfoNCE by 3: P's model must not move, and E's (the positive control,
    # trained by that term) must
    wrapper = a.work / "scaled_infonce.py"
    wrapper.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "import warm\n"
        f"assert warm.__file__ == {str(copy)!r}, warm.__file__\n"
        "original = warm.T.contrastive_loss\n"
        "warm.T.contrastive_loss = lambda *args, **kwargs: 3 * original(*args, **kwargs)\n"
        "sys.argv = [warm.__file__] + sys.argv[1:]\n"
        "warm.main()\n"
    )
    train(wrapper, bank, a.work / "run_P_scaled", a.steps, P)
    train(wrapper, bank, a.work / "run_E_scaled", a.steps, NO_PREDICT + ["--backbone", "ae"])
    gap = largest_gap(a.work / "run_P", a.work / "run_P_scaled")
    control = largest_gap(a.work / "run_E", a.work / "run_E_scaled")
    heldout = [r["heldout"]["heldout_loss"] for r in history("run_P_scaled")]
    print(f"InfoNCE scaled by 3: arm P's largest difference from arm P {gap:.3g} (0: the InfoNCE trains nothing); "
          f"arm E's from arm E {control:.3g} (the control: must move); P's logged held-out InfoNCE "
          f"{[round(v, 3) for v in heldout]}", flush=True)
    ok &= gap == 0.0 and control > 0
    print("CHECK COPY", "PASSES" if ok else "FAILS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
