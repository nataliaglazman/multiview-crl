"""Stage 273's copy and export check (rules in causal/stage273/NOTES.md), on the PC, CPU only, on a synthetic stand-in
bank (no ADNI data): the first 64 training and 32 validation subjects of bank_causal_nofield_fixedpos at 64^3, their
residuals, with made-up subject IDs.

  1. job_train.sh: H's flags are stage 267 R's with --cut-residual replaced by --hybrid; EVERY 2000.
  2. Off: stage 267's copy (cee2a4d38d02) and this copy, each with R's flags and with E512's (stage 251's), leave the
     same weights to the last bit and the same report history (effective rank within 1e-5 relative, the rest exact).
  3. H: each view's start is C's untrained backbone as the trainer builds it for the seed (one input channel), the
     linear map the seed's draw, every other tensor the trainer's usual build; the build moves no global random state;
     the block average equals nn.AvgPool3d; the trainer's line names the network, and job_train.sh's pattern matches
     the line it prints at edge 96; every batch has one channel; the InfoNCE trains at every step; the weights move.
  4. Refused: --hybrid without --backbone ae, and with --residual, --cut-residual, --shared-encoder, --vicreg or
     --recon-only.
  5. Export (job_train.sh's commands: this stage's export273.py with its warm.py, the cluster's adni_width.py
     04369a9e05ec): H's final run and a checkpoint folder give finite 512-unit codes equal to the trained encoders on
     clean scans, IDs in order; an R run exported by export273.py equals its export by stage 228's export228.py; the
     curve script writes every evaluation.

  ~/miniconda3/envs/monai_env/bin/python causal/stage273/check_copy273.py SOURCE_BANK ADNI_WIDTH_CLUSTER WORKDIR

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. (each run
sets its own trainer path). Writes check_copy273.txt beside this file. Stage 267's check_copy267.py, adapted.
"""

import argparse
import copy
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
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # the repo root
D = HERE.parents[1]  # out/burden_feasibility_20261102
STAGE228 = HERE.parent / "stage228"
STAGE251 = HERE.parent / "stage251"
STAGE267 = HERE.parent / "stage267"
WARM228, EXPORT228, WARM267, WIDTH = "9a37181e57fe", "e39d2e2c8bc3", "cee2a4d38d02", "04369a9e05ec"
SIZES = {"train": 64, "val": 32}
UNITS, EDGE, STEPS, SEED = 512, 64, 6, 42
THREADS = "4"
RANK_TOL = 1e-5

DRIVER = r"""
import json, os, sys
sys.path.insert(0, os.environ["STAGE273"])
import torch, warm
assert warm.__file__ == os.path.join(os.environ["STAGE273"], "warm.py"), warm.__file__
calls = {"infonce_grad": 0, "infonce_nograd": 0, "channels": [], "hybrid": 0, "hybrid_rng_unmoved": None}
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
original_hybrid = warm.hybrid_arm
def hybrid_arm(model, *args, **kwargs):
    before = torch.get_rng_state()
    pool = original_hybrid(model, *args, **kwargs)
    calls["hybrid"] += 1
    calls["hybrid_rng_unmoved"] = bool(torch.equal(before, torch.get_rng_state()))
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, os.environ["CHECK_START"])
    return pool
warm.hybrid_arm = hybrid_arm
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


def common_of(job):
    common = re.search(r"^COMMON=\((.*?)\)$", job.read_text(), flags=re.M | re.S)[1].split()
    common[common.index("--t1key") + 1] = "t1_04"
    return common


def job_273():
    """This stage's job_train.sh: COMMON, EXTRA, EVERY, the gate-N pattern and the curve script."""
    job = (HERE / "job_train.sh").read_text()
    extra = re.search(r"^EXTRA=\((.*?)\)$", job, flags=re.M)[1].split()
    every = int(re.search(r"^EVERY=(\d+)$", job, flags=re.M)[1])
    mark = re.search(r'^MARK="(.*)"$', job, flags=re.M)[1]
    curve = re.search(r"<<'EOF'\n(.*?)\nEOF\n", job, flags=re.S)[1]
    return common_of(HERE / "job_train.sh"), extra, every, mark, curve


def extra_267():
    job = (STAGE267 / "job_train.sh").read_text()
    return {arm: flags.split() for arm, flags in re.findall(r"^\s+([VKWR])\) EXTRA=\((.*?)\);", job, flags=re.M)}


def env_for(trainer_dir, width_dir=None):
    path = [str(trainer_dir)] + ([str(width_dir)] if width_dir else []) + [
        str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
    return dict(os.environ, PYTHONPATH=":".join(path), OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
                PYTHONWARNINGS="ignore", CUDA_VISIBLE_DEVICES="", STAGE273=str(HERE))


def train(script, trainer_dir, bank, out, flags, every=STEPS // 2, steps=STEPS, extra_env=None):
    cmd = [sys.executable, str(script), str(bank), str(out), "cold", str(steps), str(every), *flags,
           "--seed", str(SEED), "--device", "cpu"]
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**env_for(trainer_dir), **(extra_env or {})},
                              cwd=ROOT)
    text = log.read_text()
    if done.returncode != 0 or "DONE" not in text:
        raise SystemExit(f"{script} {' '.join(flags)} failed (log {log}):\n" + text[-3000:])
    return text


def refused(bank, out, flags, word):
    cmd = [sys.executable, str(HERE / "warm.py"), str(bank), str(out), "cold", "2", "1", *flags, "--seed", str(SEED),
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


def export(script_dir, script, run, out, width_dir):
    """job_train.sh's export command: the export script with its own folder's warm.py first on the path."""
    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, str(script_dir / script), str(out), str(run)], capture_output=True,
                          text=True, env=env_for(script_dir, width_dir), cwd=ROOT)
    if done.returncode != 0:
        raise SystemExit(f"export of {run} failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    return out / f"{run.name}.npz", done.stdout


def checkpoint_folder(run, step, root):
    """job_train.sh's step-10,000 folder: the run's report and that checkpoint as model.pt."""
    f = root / f"{run.name}_step{step}"
    f.mkdir(parents=True)
    shutil.copy(run / "report.json", f / "report.json")
    shutil.copy(run / f"model_{step:05d}.pt", f / "model.pt")
    return f


def direct_codes(warm, run, bank, checkpoint=None):
    """The trained encoders applied to the clean validation scans, view by view, through this stage's loader."""
    _, model, pool, residual, _ = warm.load_ae_run(run, "cpu", trained=True)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state["model"])
        pool.load_state_dict(state["pool"])
    val = warm.Bank(str(bank), "val", "t1_04", None, residual, real=True)
    x = val.images(np.arange(len(val)), "cpu")
    n = len(val)
    with torch.no_grad():
        return [model.encoder(x[:n]).flatten(1).numpy(), model.encoder_v1(x[n:]).flatten(1).numpy()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("width", type=Path, help="the cluster's stage90/adni_width.py, copied")
    p.add_argument("work", type=Path)
    a = p.parse_args()
    if sha(STAGE228 / "warm.py") != WARM228 or sha(STAGE228 / "export228.py") != EXPORT228:
        raise SystemExit("stage 228's warm.py or export228.py is not the expected one")
    if sha(STAGE267 / "warm.py") != WARM267:
        raise SystemExit("stage 267's warm.py is not the expected one")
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

    say(f"copy {sha(HERE / 'warm.py')} export273 {sha(HERE / 'export273.py')} job_train.sh {sha(HERE / 'job_train.sh')}"
        f" | stage 267's copy {WARM267}, stage 228's copy {WARM228} export228 {EXPORT228} adni_width (cluster) {WIDTH}"
        f" | stand-in training rows {SIZES['train']}, edge {EDGE}, steps {STEPS}")

    # 1. The job's flags
    common, extra, every, mark, curve_script = job_273()
    r_flags = common_of(STAGE267 / "job_train.sh") + extra_267()["R"]
    h_flags = common + extra
    e512 = common_of(STAGE251 / "job_train.sh")
    same = (common == common_of(STAGE267 / "job_train.sh") and extra == ["--hybrid"] and every == 2000
            and extra_267()["R"] == ["--cut-residual"])
    say(f"job_train.sh: H's flags are stage 267 R's with --cut-residual replaced by --hybrid, EVERY 2000: {check(same)}")

    # 2. Off: this copy equals stage 267's with R's flags and with E512's
    for name, flags in (("R", r_flags), ("E512", e512)):
        train(STAGE267 / "warm.py", STAGE267, bank, a.work / f"run267_{name}", flags)
        text = train(HERE / "warm.py", HERE, bank, a.work / f"run273_{name}", flags)
        gap = largest_gap(a.work / f"run267_{name}", a.work / f"run273_{name}")
        equal, rank_gap = same_history(history(a.work / f"run267_{name}"), history(a.work / f"run273_{name}"))
        quiet = "backbone: C's map" not in text
        say(f"off ({name}'s flags): largest difference from stage 267's copy {gap:.3g}; report history equal {equal} "
            f"(effective rank's largest relative gap {rank_gap:.1e}); no hybrid line {quiet}")
        check(gap == 0.0 and equal and quiet)

    # 3. H: the start, the line, the batches, the training
    out, start = a.work / "calls_H.json", a.work / "start_H.pt"
    text_h = train(a.work / "driver.py", HERE, bank, a.work / "run273_H", h_flags, extra_env={
        "CHECK_OUT": str(out), "CHECK_START": str(start)})
    calls = json.loads(out.read_text())
    h0 = torch.load(start, map_location="cpu")
    sys.path[:0] = [str(HERE), str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
    import warm

    assert warm.__file__ == str(HERE / "warm.py"), warm.__file__
    args = warm.run_args()
    torch.manual_seed(SEED)
    fresh = warm.T.build_encoder(args)
    fs = fresh.state_dict()
    backbone_equal = all(
        set(k for k in h0 if k.startswith(f"{view}.backbone.")) == set(f"{view}.backbone." + j for j in
                                                                     fresh.encoder.state_dict())
        and all(torch.equal(h0[f"{view}.backbone.{j}"], v) for j, v in fresh.encoder.state_dict().items())
        for view in ("encoder", "encoder_v1"))
    one_channel = tuple(h0["encoder.backbone.layers.0.0.weight"].shape) == (32, 1, 4, 4, 4)
    rest = [k for k in fs if not k.startswith(("encoder.", "encoder_v1."))]
    rest_equal = all(torch.equal(h0[k], fs[k]) for k in rest) and not [
        k for k in h0 if not k.startswith(("encoder.", "encoder_v1.")) and k not in fs]
    cells = EDGE // 16
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        lin = nn.Linear(64 * cells**3, UNITS)
    linear_equal = all(torch.equal(h0[f"{view}.linear.weight"], lin.weight) and torch.equal(h0[f"{view}.linear.bias"],
                       lin.bias) for view in ("encoder", "encoder_v1"))
    keys_ok = set(h0) == set(rest) | {k for k in h0 if k.startswith(("encoder.backbone.", "encoder_v1.backbone."))} | {
        f"{view}.linear.{w}" for view in ("encoder", "encoder_v1") for w in ("weight", "bias")}
    say(f"H start: both views' backbones are C's untrained backbone for seed {SEED} {backbone_equal}, one input "
        f"channel {one_channel}; the linear map ({64 * cells**3} -> {UNITS}) is the seed's draw in both views "
        f"{linear_equal}; every other tensor the trainer's usual build {rest_equal}; no other tensors {keys_ok}")
    check(backbone_equal and one_channel and linear_equal and rest_equal and keys_ok)
    net = warm.MapHybrid(copy.deepcopy(fresh.encoder), lin, (EDGE // 4) // cells)
    val = warm.Bank(str(bank), "val", "t1_04", None, False, real=True)
    x = val.images(np.arange(len(val)), "cpu")[: len(val)]
    with torch.no_grad():
        h = net.backbone(x)
        pooled = F.avg_pool3d(h, net.block)
        mine = h.reshape(*h.shape[:2], cells, net.block, cells, net.block, cells, net.block).mean((3, 5, 7))
        h64 = h.double()
        mine64 = h64.reshape(*h.shape[:2], cells, net.block, cells, net.block, cells, net.block).mean((3, 5, 7))
        gap64 = float((F.avg_pool3d(h64, net.block) - mine64).abs().max())
        whole = net(x).flatten(1)
        via_pool = lin(pooled.flatten(1))
    pool_gap, net_gap = float((pooled - mine).abs().max()), float((whole - via_pool).abs().max())
    scale = float(pooled.abs().max())
    say(f"H block average: map {tuple(h.shape[1:])} -> {tuple(pooled.shape[1:])}; against nn.AvgPool3d largest "
        f"difference in float64 {gap64:.2g}, in float32 {pool_gap:.2g} ({pool_gap / scale:.1g} of the largest average "
        f"{scale:.3g}: summation order); the network against avg_pool3d then the linear map {net_gap:.2g}")
    check(gap64 <= 1e-12 and pool_gap <= 1e-6 * scale and net_gap <= 1e-5 and tuple(pooled.shape[2:]) == (cells,) * 3)
    line = re.search(r"^backbone: C's map .*$", text_h, flags=re.M)
    want = (f"backbone: C's map per view (the recipe's backbone, 465762 weights) averaged over 4 x 4 x 4 blocks, "
            f"flatten, one linear map {64 * cells**3} -> {UNITS}; edge {EDGE} code units {UNITS}")
    big = warm.T.build_encoder(args)
    warm.hybrid_arm(big, SEED, args.hidden_channels, args.downscale_factor, 96, UNITS)
    line96 = warm.hybrid_line(big, 96, UNITS)
    grep = subprocess.run(["grep", "-qE", mark], input=line96 + "\n", text=True)
    say(f"H line: {line[0] if line else 'NO HYBRID LINE'} (as expected {bool(line) and line[0] == want}); at edge 96 "
        f"the trainer prints '{line96}', which job_train.sh's pattern matches {grep.returncode == 0}")
    check(line and line[0] == want and grep.returncode == 0)
    moved = largest_gap(a.work / "run273_H", a.work / "run273_H", "model_00003.pt", "model.pt") > 0
    h_first = history(a.work / "run273_H")[0]["heldout"]
    finite0 = np.isfinite(h_first["heldout_loss"])
    say(f"H run: the build ran {calls['hybrid']} time(s) and moved no global random state {calls['hybrid_rng_unmoved']}; "
        f"batches with {calls['channels']} channel(s); the InfoNCE with gradient at {calls['infonce_grad']} of {STEPS} "
        f"steps; the weights move between steps 3 and 6 {moved}; step 0's held-out loss finite {finite0}")
    check(calls["hybrid"] == 1 and calls["hybrid_rng_unmoved"] and calls["channels"] == [1]
          and calls["infonce_grad"] == STEPS and moved and finite0)

    # 4. Refusals
    no_ae = common[:common.index("--backbone")]
    tries = {"without --backbone ae": no_ae + ["--hybrid"], "with --residual": h_flags + ["--residual"],
             "with --cut-residual": h_flags + ["--cut-residual"], "with --shared-encoder": h_flags + ["--shared-encoder"],
             "with --vicreg": h_flags + ["--vicreg"], "with --recon-only": h_flags + ["--recon-only"]}
    got = {k: refused(bank, a.work / f"refused{i}", f, "--hybrid") for i, (k, f) in enumerate(tries.items())}
    say("refused: " + "; ".join(f"--hybrid {k} {v}" for k, v in got.items()))
    check(all(got.values()))

    # 5. Exports and the curve
    run_h = a.work / "run273_H"
    targets = [("H final", *export(HERE, "export273.py", run_h, a.work / "exports", width_dir), run_h, None)]
    folder = checkpoint_folder(run_h, STEPS // 2, a.work / "runs_ckpt")
    targets.append((f"H step {STEPS // 2}", *export(HERE, "export273.py", folder, a.work / "exports_ckpt", width_dir),
                    run_h, run_h / f"model_{STEPS // 2:05d}.pt"))
    for label, path, log, run, ckpt in targets:
        with np.load(path) as d:
            code = np.asarray(d["code_val"], dtype=np.float64)
            finite = all(np.isfinite(np.asarray(d[k], dtype=np.float64)).all() for k in d.files if k.startswith("code_"))
            ids = d["ids_val"].astype(str).tolist() == [f"standinval{i:03d}" for i in range(SIZES["val"])]
        want_codes = np.stack(direct_codes(warm, run, bank, ckpt))
        close = code.shape == (2, SIZES["val"], UNITS) and np.allclose(code, want_codes, atol=1e-5, rtol=1e-4)
        named = "C's map averaged to 6^3" in log
        say(f"export, {label}: codes {code.shape}, finite {finite}; equal to the trained encoders on clean scans "
            f"{close} (largest difference {float(np.abs(code - want_codes).max()):.2g}); IDs in order {ids}; the "
            f"export names the hybrid {named}")
        check(finite and close and ids and named)
    r273, _ = export(HERE, "export273.py", a.work / "run273_R", a.work / "exports_r273", width_dir)
    r228, _ = export(STAGE228, "export228.py", a.work / "run273_R", a.work / "exports_r228", width_dir)
    with np.load(r273) as x1, np.load(r228) as x2:
        keys = sorted(k for k in x1.files if k != "meta")
        r_same = keys == sorted(k for k in x2.files if k != "meta") and all(np.array_equal(x1[k], x2[k]) for k in keys)
    say(f"export, R: export273.py's arrays equal stage 228's export228.py's {r_same} ({', '.join(keys)})")
    check(r_same)
    curve_out = a.work / "curve_H.json"
    done = subprocess.run([sys.executable, "-c", curve_script, str(run_h / "report.json"), str(curve_out)],
                          capture_output=True, text=True, cwd=ROOT)
    curve = json.loads(curve_out.read_text())["curve"] if done.returncode == 0 else []
    steps_ok = [r["step"] for r in curve] == [0, STEPS // 2, STEPS] and all(np.isfinite(r["heldout_loss"]) for r in curve)
    say(f"curve script: {len(curve)} evaluations at steps {[r['step'] for r in curve]}, finite {steps_ok} "
        f"({done.stdout.strip()})")
    check(steps_ok)

    say("CHECK COPY 273 " + ("PASSES" if ok else "FAILS"))
    (HERE / "check_copy273.txt").write_text("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
