"""Stage 251's build check (rules in causal/stage251/NOTES.md), on the PC, CPU only, on a synthetic stand-in bank (no
ADNI data). Both arms run stage 228's trainer copy (warm.py 9a37181e57fe) unchanged, with job_train.sh's own flags read
from that file (only --t1key changed to the stand-in's t1_04), at 512 units:
  - E512 (--backbone ae) and P512 (--backbone ae --recon-only) train: the encoders move from their untrained twin
    (warm.load_ae_run at the run's seed), nothing else in the network moves, the code is 512 wide and the encoders read
    two channels; P512 saves its decoders at weight 1 and logs a finite held-out reconstruction at every evaluation;
    E512 has no decoders.
  - P512 starts where E512 starts (the same untrained network).
  - P512 trains nothing through the InfoNCE: with the global InfoNCE scaled by 3 (a wrapper; --backbone ae refuses
    --tau), P512 equals P512 exactly, while E512 (the control) moves.
  - Both reload for export through export228.load and give finite 512-unit codes equal to their encoders' linear maps.

  ~/miniconda3/envs/monai_env/bin/python causal/stage251/check251.py BANK WORKDIR [--steps 6]

Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102/causal/stage228:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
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
STAGE228 = HERE.parent / "stage228"
WARM, EXPORT = "9a37181e57fe", "e39d2e2c8bc3"
UNITS, EDGE = 512, 64  # the stand-in bank's edge: four stride-2 convolutions leave 4^3 cells


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def job_flags():
    """job_train.sh's COMMON flags and each arm's EXTRA, as the job passes them."""
    job = (HERE / "job_train.sh").read_text()
    common = re.search(r"^COMMON=\((.*?)\)$", job, flags=re.M | re.S)[1].split()
    extra = {arm: flags.split() for arm, flags in re.findall(r"^\s+([EP])\) EXTRA=\((.*?)\);", job, flags=re.M)}
    i = common.index("--t1key")
    common[i + 1] = "t1_04"
    return common, extra


def train(script, bank, out, steps, flags):
    cmd = [sys.executable, str(script), str(bank), str(out), "cold", str(steps), str(steps // 2), *flags,
           "--seed", "42", "--device", "cpu"]
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONWARNINGS="ignore")
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    text = log.read_text()
    if done.returncode != 0 or "DONE" not in text:
        raise SystemExit(f"{script} {' '.join(flags)} failed (log {log}):\n" + text[-3000:])
    return text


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--steps", type=int, default=6)
    a = p.parse_args()
    copy = STAGE228 / "warm.py"
    if sha(copy) != WARM or sha(STAGE228 / "export228.py") != EXPORT:
        raise SystemExit("stage 228's warm.py or export228.py is not the expected one")
    if a.work.exists():
        shutil.rmtree(a.work)
    a.work.mkdir(parents=True)
    common, extra = job_flags()
    print(f"warm {sha(copy)} export228 {sha(STAGE228 / 'export228.py')} job_train.sh {sha(HERE / 'job_train.sh')}",
          flush=True)
    print("job flags:", " ".join(common), "| E", " ".join(extra["E"]) or "-", "| P", " ".join(extra["P"]), flush=True)
    ok = "--content-units" in common and common[common.index("--content-units") + 1] == str(UNITS)
    ok &= extra == {"E": [], "P": ["--recon-only"]} and "--backbone" in common and "--residual" in common

    sys.path.insert(0, str(STAGE228))
    import code_audit
    import export228  # imports warm: stage 228's copy, first on the path, as in the export job

    assert Path(code_audit.warm.__file__).resolve() == copy.resolve(), code_audit.warm.__file__
    assert code_audit.warm is export228.warm
    warm = export228.warm
    ours = ("encoder.net.", "encoder_v1.net.")

    def history(run):
        return json.loads((a.work / run / "report.json").read_text())["history"]

    for arm, name in (("E", "E512"), ("P", "P512")):
        log = train(copy, a.bank, a.work / f"run_{name}", a.steps, common + extra[arm])
        state = torch.load(a.work / f"run_{name}" / "model.pt", map_location="cpu")
        _, untrained, _, residual0, _ = warm.load_ae_run(a.work / f"run_{name}", "cpu", trained=False)
        s0, s1 = untrained.state_dict(), state["model"]
        gap = max(float((s1[k].double() - s0[k].double()).abs().max()) for k in s1 if k.startswith(ours))
        rest = set(s0) == set(s1) and all(torch.equal(s0[k], s1[k]) for k in s1 if not k.startswith(ours))
        first = state["model"]["encoder.net.0.weight"]
        shape = tuple(state["model"]["encoder.net.9.weight"].shape)
        checks = ("backbone: stage 157's autoencoder encoder per view" in log and "predict" not in state
                  and first.shape[1] == 2 and residual0 and shape == (UNITS, 64 * (EDGE // 16) ** 3) and rest)
        if arm == "P":
            logged = [r.get("heldout_recon") for r in history(f"run_{name}")]
            checks &= ("reconstruction only" in log and "recon" in state and state["recon"]["weight"] == 1.0
                       and len(logged) == 3 and all(v is not None and np.isfinite(v) for v in logged))
        else:
            logged = [r.get("heldout_recon") for r in history(f"run_{name}")]
            checks &= "recon" not in state and all(v is None for v in logged) and "reconstruction only" not in log
        report, model, pool, residual1, step = export228.load(a.work / f"run_{name}", "cpu")
        bank_t = warm.Bank(str(a.bank), "val", "t1_04", 8, residual1, real=True)
        bank_train = warm.Bank(str(a.bank), "train", "t1_04", None, residual1, real=True)
        pool = warm.recalibrated_pool(model, pool, bank_train, "cpu")
        codes = warm.features(model, bank_t, "cpu", pool=pool)["code"]
        loads = step == a.steps and all(np.isfinite(c).all() and c.shape == (8, UNITS) for c in codes)
        x = bank_t.images(np.arange(4), "cpu")
        with torch.no_grad():
            direct = torch.cat([model.encoder.net(x[:4]), model.encoder_v1.net(x[4:])])
            checks &= bool(torch.allclose(pool(model._encode(x, 2, None)), direct)) and x.shape[1] == 2
        trains = gap > 0
        ok &= trains and loads and checks
        print(f"arm {name}: encoders move (difference {gap:.3g}) {trains}; the rest of the network untouched {rest}; "
              f"linear map {shape}; input channels {first.shape[1]}; reloads for export with finite {UNITS}-unit codes "
              f"{loads}; held-out reconstruction logged {[None if v is None else round(v, 5) for v in logged]}; "
              f"checks {checks}", flush=True)

    _, p0, _, _, _ = warm.load_ae_run(a.work / "run_P512", "cpu", trained=False)
    _, e0, _, _, _ = warm.load_ae_run(a.work / "run_E512", "cpu", trained=False)
    sp, se = p0.state_dict(), e0.state_dict()
    start = set(sp) == set(se) and all(torch.equal(sp[k], se[k]) for k in sp)
    ok &= start
    print(f"P512 starts from E512's untrained network {start}", flush=True)

    wrapper = a.work / "scaled_infonce.py"
    wrapper.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(STAGE228)!r})\n"
        "import warm\n"
        f"assert warm.__file__ == {str(copy)!r}, warm.__file__\n"
        "original = warm.T.contrastive_loss\n"
        "warm.T.contrastive_loss = lambda *args, **kwargs: 3 * original(*args, **kwargs)\n"
        "sys.argv = [warm.__file__] + sys.argv[1:]\n"
        "warm.main()\n"
    )
    train(wrapper, a.bank, a.work / "run_P512_scaled", a.steps, common + extra["P"])
    train(wrapper, a.bank, a.work / "run_E512_scaled", a.steps, common + extra["E"])
    gap = largest_gap(a.work / "run_P512", a.work / "run_P512_scaled")
    control = largest_gap(a.work / "run_E512", a.work / "run_E512_scaled")
    print(f"InfoNCE scaled by 3: P512's largest difference from P512 {gap:.3g} (0: the InfoNCE trains nothing); "
          f"E512's from E512 {control:.3g} (the control: must move)", flush=True)
    ok &= gap == 0.0 and control > 0
    print("CHECK 251", "PASSES" if ok else "FAILS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
