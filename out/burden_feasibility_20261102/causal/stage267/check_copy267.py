"""Stage 267's copy and export check (rules in causal/stage267/NOTES.md), on the PC, CPU only, on a synthetic stand-in
bank (no ADNI data): the first 64 training and 32 validation subjects of bank_causal_nofield_fixedpos at 64^3, their
residuals, with made-up subject IDs.

  1. Off: stage 228's copy (9a37181e57fe) with E512's flags (stage 251's job_train.sh) and this copy with arm K's flags
     (this stage's job_train.sh: E512's) leave the same weights to the last bit and the same report history (effective
     rank, a threaded float32 eigen-solve whose last bit moves run to run, within 1e-5 relative; the rest exact).
  2. K: this copy evaluated and checkpointed at every step leaves the same weights as when evaluated twice, so the
     evaluations draw nothing from training's random streams; job_train.sh's curve script writes every evaluation.
  3. V: 50 steps, so the 50-step log line appears. The objective line; every training step calls VICReg with gradient
     and the InfoNCE without (E512's flags: the InfoNCE with gradient, VICReg never); the 50-step line holds vicreg, inv,
     var, cov and global, and stage 251's parser reads it; step 0's evaluation is E512's; the weights move from E512's.
  4. W: at every checkpoint both views' networks hold the same tensors, moved from the start; step 0's evaluation is
     E512's; the shared-encoder line.
  5. R: the start equals E512's untrained network with the residual channel's weights cut (every other tensor equal),
     E512's untrained network on [scan, 0] gives the start's codes on the scan, the cut moves no global random state,
     and every batch the network reads has one channel.
  6. Refused: each flag without --backbone ae, --cut-residual with --residual, --vicreg with --recon-only.
  7. Export (job_train.sh's commands: stage 228's export228.py with its warm.py, the cluster's adni_width.py
     04369a9e05ec): every arm's final export and K's checkpoints give finite 512-unit codes equal to the trained
     encoders on clean scans, IDs in order.

  ~/miniconda3/envs/monai_env/bin/python causal/stage267/check_copy267.py SOURCE_BANK ADNI_WIDTH_CLUSTER WORKDIR

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. (each run
sets its own trainer path). Writes check_copy267.txt beside this file. Stage 266's check_copy266.py, adapted.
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
UNITS, EDGE, STEPS, LONG = 512, 64, 6, 50
THREADS = "4"

DRIVER = r"""
import json, os, sys
sys.path.insert(0, os.environ["STAGE267"])
import torch, warm
assert warm.__file__ == os.path.join(os.environ["STAGE267"], "warm.py"), warm.__file__
calls = {"vicreg_grad": 0, "vicreg_nograd": 0, "infonce_grad": 0, "infonce_nograd": 0, "channels": [],
         "cut": 0, "cut_rng_unmoved": None}
import vicreg267
original_vicreg = vicreg267.vicreg
def vicreg(*args, **kwargs):
    calls["vicreg_grad" if torch.is_grad_enabled() else "vicreg_nograd"] += 1
    return original_vicreg(*args, **kwargs)
vicreg267.vicreg = vicreg
original_loss = warm.T.contrastive_loss
def contrastive_loss(*args, **kwargs):
    calls["infonce_grad" if torch.is_grad_enabled() else "infonce_nograd"] += 1
    return original_loss(*args, **kwargs)
warm.T.contrastive_loss = contrastive_loss
original_images = warm.Bank.images
def images(self, *args, **kwargs):
    x = original_images(self, *args, **kwargs)
    calls["channels"].append(int(x.shape[1]))
    return x
warm.Bank.images = images
original_cut = warm.cut_residual_channel
def cut(model):
    before = torch.get_rng_state()
    original_cut(model)
    calls["cut"] += 1
    calls["cut_rng_unmoved"] = bool(torch.equal(before, torch.get_rng_state()))
    torch.save({k: v.clone() for k, v in model.state_dict().items()}, os.environ["CHECK_START"])
warm.cut_residual_channel = cut
sys.argv = [warm.__file__] + sys.argv[1:]
try:
    warm.main()
finally:
    calls["channels"] = sorted(set(calls["channels"]))
    with open(os.environ["CHECK_OUT"], "w") as f:
        json.dump(calls, f)
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def stand_in(source, out):
    """The first subjects of a synthetic bank: every file warm.py --real [--residual] --t1key t1_04 and the export read,
    validation linked as test, and made-up IDs."""
    out.mkdir(parents=True, exist_ok=True)
    for split, n in SIZES.items():
        for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
            np.save(out / f"{split}_{key}.npy", np.asarray(np.load(source / f"{split}_{key}.npy", mmap_mode="r")[:n]))
    for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
        shutil.copy(out / f"val_{key}.npy", out / f"test_{key}.npy")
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


def flags_267():
    """This stage's job_train.sh COMMON and each arm's EXTRA, --t1key changed to the stand-in's."""
    job = (HERE / "job_train.sh").read_text()
    common = re.search(r"^COMMON=\((.*?)\)$", job, flags=re.M | re.S)[1].split()
    common[common.index("--t1key") + 1] = "t1_04"
    extra = {arm: flags.split() for arm, flags in re.findall(r"^\s+([VKWR])\) EXTRA=\((.*?)\);", job, flags=re.M)}
    every = {arm: int(m) for arm, m in re.findall(r"^\s+([VKWR])\) EXTRA=.*?EVERY=(\d+)", job, flags=re.M)}
    curve = re.search(r"<<'EOF'\n(.*?)\nEOF\n", job, flags=re.S)[1]
    return common, extra, every, curve


def env_for(trainer_dir, width_dir=None):
    path = [str(trainer_dir)] + ([str(width_dir)] if width_dir else []) + [
        str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
    return dict(os.environ, PYTHONPATH=":".join(path), OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
                PYTHONWARNINGS="ignore", CUDA_VISIBLE_DEVICES="", STAGE267=str(HERE))


def train(script, trainer_dir, bank, out, flags, every=STEPS // 2, steps=STEPS, extra_env=None):
    cmd = [sys.executable, str(script), str(bank), str(out), "cold", str(steps), str(every), *flags,
           "--seed", "42", "--device", "cpu"]
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**env_for(trainer_dir), **(extra_env or {})},
                              cwd=ROOT)
    text = log.read_text()
    if done.returncode != 0 or "DONE" not in text:
        raise SystemExit(f"{script} {' '.join(flags)} failed (log {log}):\n" + text[-3000:])
    return text


def instrumented(work, bank, name, flags, every=STEPS // 2, steps=STEPS):
    out, start = work / f"calls_{name}.json", work / f"start_{name}.pt"
    text = train(work / "driver.py", HERE, bank, work / f"run267_{name}", flags, every, steps,
                 {"CHECK_OUT": str(out), "CHECK_START": str(start)})
    return text, json.loads(out.read_text()), start


def refused(bank, out, flags, word):
    cmd = [sys.executable, str(HERE / "warm.py"), str(bank), str(out), "cold", "2", "1", *flags, "--seed", "42",
           "--device", "cpu"]
    done = subprocess.run(cmd, capture_output=True, text=True, env=env_for(HERE), cwd=ROOT)
    return done.returncode != 0 and word in (done.stderr + done.stdout) and not out.exists()


def states(run, name="model.pt"):
    s = torch.load(run / name, map_location="cpu")
    return s["model"], s["pool"]


def largest_gap(a, b, name_a="model.pt", name_b="model.pt"):
    """The largest difference over every tensor two saved states hold (inf if their keys or shapes differ)."""
    worst = 0.0
    for x, y in zip(states(a, name_a), states(b, name_b)):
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


RANK_TOL = 1e-5


def same_history(x, y, rank=False):
    """(equal, largest relative gap in effective rank): every entry exact except effective rank's, within RANK_TOL."""
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) != set(y):
            return False, float("inf")
        parts = [same_history(x[k], y[k], rank or k == "effective_rank") for k in x]
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            return False, float("inf")
        parts = [same_history(p, q, rank) for p, q in zip(x, y)]
    elif rank and isinstance(x, float) and isinstance(y, float):
        gap = abs(x - y) / max(abs(x), abs(y), 1e-12)
        return gap <= RANK_TOL, gap
    else:
        return x == y, 0.0
    return all(e for e, _ in parts), max([g for _, g in parts], default=0.0)


def export(run, out, width_dir):
    """job_train.sh's export command: stage 228's export228.py with its warm.py first on the path."""
    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, str(STAGE228 / "export228.py"), str(out), str(run)], capture_output=True,
                          text=True, env=env_for(STAGE228, width_dir), cwd=ROOT)
    if done.returncode != 0:
        raise SystemExit(f"export of {run} failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    return out / f"{run.name}.npz"


def checkpoint_folder(run, step, root):
    """job_train.sh's checkpoint(): a folder holding the run's report and that checkpoint as model.pt."""
    f = root / f"{run.name}_step{step}"
    f.mkdir(parents=True)
    shutil.copy(run / "report.json", f / "report.json")
    shutil.copy(run / f"model_{step:05d}.pt", f / "model.pt")
    return f


def direct_codes(warm, run, bank, checkpoint=None):
    """The trained encoders applied to the clean validation scans, view by view, through stage 228's loader (as the
    export loads a run)."""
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
    (a.work / "driver.py").write_text(DRIVER)
    lines, ok = [], True

    def say(text):
        lines.append(text)
        print(text, flush=True)

    def check(flag):
        nonlocal ok
        ok &= bool(flag)
        return bool(flag)

    say(f"copy {sha(HERE / 'warm.py')} vicreg267 {sha(HERE / 'vicreg267.py')} job_train.sh {sha(HERE / 'job_train.sh')}"
        f" | stage 228's copy {WARM228} export228 {EXPORT228} adni_width (cluster) {WIDTH} | stand-in training rows "
        f"{SIZES['train']}, steps {STEPS} (V {LONG})")
    e512 = flags_251()
    common, extra, every, curve_script = flags_267()
    arms = {arm: common + extra[arm] for arm in "VKWR"}
    same = (sorted(arms["K"]) == sorted(e512) and extra["K"] == ["--residual"] and every == {"K": 1000}
            and extra["V"] == ["--residual", "--vicreg"] and extra["W"] == ["--residual", "--shared-encoder"]
            and extra["R"] == ["--cut-residual"])
    say(f"job_train.sh: K's flags are E512's (EVERY 1000, the others 2000); V, W, R add one flag each: {check(same)}")
    say("arm flags: " + " | ".join(f"{arm} {' '.join(extra[arm])}" for arm in "VKWR"))

    # 1. Off: the copy with K's flags equals stage 228's copy with E512's
    train(STAGE228 / "warm.py", STAGE228, bank, a.work / "run228_e512", e512)
    text_k, calls_k, _ = instrumented(a.work, bank, "K", arms["K"])
    gap = largest_gap(a.work / "run228_e512", a.work / "run267_K")
    equal, rank_gap = same_history(history(a.work / "run228_e512"), history(a.work / "run267_K"))
    quiet = not re.search(r"^(objective: VICReg|one encoder shared|input: the scan alone)", text_k, flags=re.M)
    infonce = calls_k["infonce_grad"] == STEPS and calls_k["vicreg_grad"] + calls_k["vicreg_nograd"] == 0
    say(f"off (K's flags = E512's): largest difference from stage 228's copy {gap:.3g}; report history equal {equal} (effective "
        f"rank's largest relative gap {rank_gap:.1e}); "
        f"no stage 267 lines {quiet}; the InfoNCE with gradient at {calls_k['infonce_grad']} of {STEPS} steps and VICReg "
        f"never {infonce}; batches with {calls_k['channels']} channels")
    check(gap == 0.0 and equal and quiet and infonce and calls_k["channels"] == [2])

    # 2. K: evaluating and checkpointing at every step changes no weight
    train(HERE / "warm.py", HERE, bank, a.work / "run267_K_every1", arms["K"], every=1)
    gap1 = largest_gap(a.work / "run267_K", a.work / "run267_K_every1")
    mid = largest_gap(a.work / "run267_K", a.work / "run267_K_every1", f"model_{STEPS // 2:05d}.pt",
                      f"model_{STEPS // 2:05d}.pt")
    kept = sorted(f.name for f in (a.work / "run267_K_every1").glob("model_*.pt"))
    curve_out = a.work / "curve_K.json"
    done = subprocess.run([sys.executable, "-c", curve_script, str(a.work / "run267_K_every1" / "report.json"),
                           str(curve_out)], capture_output=True, text=True, cwd=ROOT)
    curve = json.loads(curve_out.read_text())["curve"] if done.returncode == 0 else []
    steps_ok = [r["step"] for r in curve] == list(range(STEPS + 1)) and all(
        np.isfinite(r["heldout_loss"]) for r in curve)
    say(f"K: evaluated at every step against twice, largest difference at step {STEPS} {gap1:.3g} and at step "
        f"{STEPS // 2} {mid:.3g}; checkpoints kept {len(kept)} ({kept[0]} to {kept[-1]}); curve script: "
        f"{len(curve)} evaluations, steps 0 to {STEPS}, finite {steps_ok} ({done.stdout.strip()})")
    check(gap1 == 0.0 and mid == 0.0 and len(kept) == STEPS and steps_ok)

    # 3. V: VICReg trains; the InfoNCE is logged without gradient
    text_v, calls_v, _ = instrumented(a.work, bank, "V", arms["V"], every=LONG // 2, steps=LONG)
    objective = re.search(r"^objective: VICReg .*$", text_v, flags=re.M)
    sys.path.insert(0, str(STAGE251))
    import score251

    sys.path.remove(str(STAGE251))
    step_line = re.search(rf"^step +{LONG} vicreg .*s/step$", text_v, flags=re.M)
    parsed = score251.finals_of(f"run: {step_line[0]}")["run"][LONG]["train"] if step_line else {}
    logged = set(parsed) == {"vicreg", "inv", "var", "cov", "global"} and all(np.isfinite(v) for v in parsed.values())
    counted = (calls_v["vicreg_grad"] == LONG and calls_v["vicreg_nograd"] == 0 and calls_v["infonce_grad"] == 0
               and calls_v["infonce_nograd"] >= LONG)
    h0_v, h0_e = history(a.work / "run267_V")[0], history(a.work / "run228_e512")[0]
    train(STAGE228 / "warm.py", STAGE228, bank, a.work / "run228_e512_long", e512, every=LONG // 2, steps=LONG)
    moved = largest_gap(a.work / "run228_e512_long", a.work / "run267_V")
    say(f"V: {objective[0] if objective else 'NO OBJECTIVE LINE'}")
    say(f"V: VICReg with gradient at {calls_v['vicreg_grad']} of {LONG} steps (without {calls_v['vicreg_nograd']}); "
        f"the InfoNCE with gradient {calls_v['infonce_grad']} times, without {calls_v['infonce_nograd']} (training "
        f"steps, evaluations, rebuilds): {counted}")
    say(f"V: step {LONG} line read by stage 251's parser {logged}: {json.dumps(parsed)}")
    v0, v0_gap = same_history(h0_v, h0_e)
    say(f"V: step 0's evaluation is E512's {v0} (effective rank's largest relative gap {v0_gap:.1e}); largest "
        f"difference from E512's weights after {LONG} steps {moved:.3g} (must move)")
    check(objective and logged and counted and v0 and moved > 0)

    # 4. W: one network for both views
    text_w, calls_w, _ = instrumented(a.work, bank, "W", arms["W"], every=1)
    run_w = a.work / "run267_W"
    tied, moved_w = [], []
    sys.path.insert(0, str(STAGE228))
    import warm as warm228

    sys.path.remove(str(STAGE228))
    _, e0, _, _, _ = warm228.load_ae_run(a.work / "run228_e512", "cpu", trained=False)
    s0 = e0.state_dict()
    for step in range(1, STEPS + 1):
        m, _ = states(run_w, f"model_{step:05d}.pt")
        enc = {k[len("encoder."):]: v for k, v in m.items() if k.startswith("encoder.")}
        enc1 = {k[len("encoder_v1."):]: v for k, v in m.items() if k.startswith("encoder_v1.")}
        tied.append(set(enc) == set(enc1) and all(torch.equal(enc[k], enc1[k]) for k in enc))
        moved_w.append(any(not torch.equal(enc[k], s0["encoder." + k]) for k in enc))
    line_w = bool(re.search(r"^one encoder shared by both views$", text_w, flags=re.M))
    h0_w, w0_gap = same_history(history(run_w)[0], h0_e)
    say(f"W: both views' networks hold the same tensors at {sum(tied)} of {STEPS} checkpoints, moved from the start at "
        f"{sum(moved_w)}; step 0's evaluation is E512's {h0_w} (effective rank's largest relative gap {w0_gap:.1e}); "
        f"shared-encoder line {line_w}; the InfoNCE with gradient "
        f"at {calls_w['infonce_grad']} of {STEPS} steps")
    check(all(tied) and all(moved_w) and h0_w and line_w and calls_w["infonce_grad"] == STEPS)

    # 5. R: the scan alone, from E512's start with the residual channel cut
    text_r, calls_r, start_r = instrumented(a.work, bank, "R", arms["R"])
    line_r = bool(re.search(r"^input: the scan alone", text_r, flags=re.M))
    r0 = torch.load(start_r, map_location="cpu")
    first = ("encoder.net.0.weight", "encoder_v1.net.0.weight")
    rest_equal = set(r0) == set(s0) and all(torch.equal(r0[k], s0[k]) for k in s0 if k not in first)
    cut_equal = all(r0[k].shape == (16, 1, 4, 4, 4) and torch.equal(r0[k], s0[k][:, :1]) for k in first)
    val = warm228.Bank(str(bank), "val", "t1_04", None, True, real=True)
    x = val.images(np.arange(len(val)), "cpu")
    with torch.no_grad():
        e512_codes = e0.encoder.net(torch.cat([x[:, :1], torch.zeros_like(x[:, :1])], 1))
        r_net = warm228.FlatEncoder(1, EDGE, UNITS)
        r_net.load_state_dict({k[len("encoder."):]: v for k, v in r0.items() if k.startswith("encoder.")})
        r_codes = r_net.net(x[:, :1])
    codes_gap = float((e512_codes - r_codes).abs().max())
    say(f"R: {'input line present' if line_r else 'NO INPUT LINE'}; the cut ran {calls_r['cut']} time(s) and moved no "
        f"global random state {calls_r['cut_rng_unmoved']}; batches with {calls_r['channels']} channel(s)")
    say(f"R: the start's first convolution is E512's scan channel {cut_equal}; every other tensor E512's {rest_equal}; "
        f"its codes on the scan against E512's untrained codes on [scan, 0]: largest difference {codes_gap:.2g}")
    check(line_r and calls_r["cut"] == 1 and calls_r["cut_rng_unmoved"] and calls_r["channels"] == [1] and cut_equal
          and rest_equal and codes_gap <= 1e-5)

    # 6. Refusals
    no_ae = e512[:e512.index("--backbone")]
    r1 = refused(bank, a.work / "refused1", no_ae + ["--vicreg"], "--vicreg")
    r2 = refused(bank, a.work / "refused2", no_ae + ["--shared-encoder"], "--shared-encoder")
    r3 = refused(bank, a.work / "refused3", e512 + ["--cut-residual"], "--cut-residual")
    r4 = refused(bank, a.work / "refused4", e512 + ["--vicreg", "--recon-only"], "--vicreg")
    say(f"refused: --vicreg without --backbone ae {r1}; --shared-encoder without it {r2}; --cut-residual with --residual "
        f"{r3}; --vicreg with --recon-only {r4}")
    check(r1 and r2 and r3 and r4)

    # 7. Exports, as job_train.sh makes them: each arm's final run, and K's checkpoints
    runs = {"V": a.work / "run267_V", "K": a.work / "run267_K_every1", "W": run_w, "R": a.work / "run267_R"}
    targets = [(f"{arm} final", export(run, a.work / "exports", width_dir), run, None) for arm, run in runs.items()]
    for step in range(1, STEPS + 1):
        folder = checkpoint_folder(runs["K"], step, a.work / "runs_ckpt")
        targets.append((f"K step {step}", export(folder, a.work / "exports_ckpt", width_dir), runs["K"],
                        runs["K"] / f"model_{step:05d}.pt"))
    for label, path, run, ckpt in targets:
        with np.load(path) as d:
            code = np.asarray(d["code_val"], dtype=np.float64)
            finite = all(np.isfinite(np.asarray(d[k], dtype=np.float64)).all() for k in d.files if k.startswith("code_"))
            ids = d["ids_val"].astype(str).tolist() == [f"standinval{i:03d}" for i in range(SIZES["val"])]
        want = np.stack(direct_codes(warm228, run, bank, ckpt))
        close = code.shape == (2, SIZES["val"], UNITS) and np.allclose(code, want, atol=1e-5, rtol=1e-4)
        say(f"export, {label}: codes {code.shape}, finite {finite}; equal to the trained encoders on clean scans "
            f"{close} (largest difference {float(np.abs(code - want).max()):.2g}); IDs in order {ids}")
        check(finite and close and ids)

    say("CHECK COPY 267 " + ("PASSES" if ok else "FAILS"))
    (HERE / "check_copy267.txt").write_text("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
