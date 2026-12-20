"""Stage 274's copy and export check (rules in causal/stage274/NOTES.md), on the PC, CPU only, on a synthetic stand-in
bank (no ADNI data): the first 64 training and 32 validation subjects of bank_causal_nofield_fixedpos at 64^3, with
made-up subject IDs.

  1. Flat: this copy with R's flags (stage 267's job_train.sh: E512's flags with --cut-residual) leaves the same weights
     as stage 267's copy (cee2a4d38d02) with them, to the last bit, and the same report history (effective rank within
     1e-5 relative, as in stage 267's check; the rest exact).
  2. G and S (this stage's job_train.sh flags): the start's convolutions equal R's start, every tensor; the readout has
     the weights the rules give; the readout line; batches of one channel; the InfoNCE with gradient at every step; the
     weights move.
  3. What each readout can see: G's code is unchanged when the map changes inside each 2 x 2 x 2 block with the block
     means kept; S's code is unchanged when the map's cells are shuffled; R's changes under both (it sees everything).
  4. Refused: --readout grid3 or shared without --backbone ae.
  5. Export (job_train.sh's commands: export274.py with this copy, the cluster's adni_width.py 04369a9e05ec): each
     arm's final export and G's and S's checkpoint folders give finite 512-unit codes equal to the trained encoders on
     clean scans, IDs in order; on R's run, export274 gives stage 228's export228 codes exactly.

  ~/miniconda3/envs/monai_env/bin/python causal/stage274/check_copy274.py SOURCE_BANK ADNI_WIDTH_CLUSTER WORKDIR

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. (each run
sets its own trainer path). Writes check_copy274.txt beside this file. Stage 267's check_copy267.py, adapted.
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
STAGE267 = HERE.parent / "stage267"
WARM267, EXPORT228, WIDTH = "cee2a4d38d02", "e39d2e2c8bc3", "04369a9e05ec"
SIZES = {"train": 64, "val": 32}
UNITS, EDGE, STEPS = 512, 64, 6
READOUT_WEIGHTS = {"grid3": 64 * 2**3 * UNITS + UNITS, "shared": 64 * UNITS + UNITS + UNITS * UNITS + UNITS}
THREADS = "4"

DRIVER = r"""
import json, os, sys
sys.path.insert(0, os.environ["TRAINER"])
import torch, warm
assert warm.__file__ == os.path.join(os.environ["TRAINER"], "warm.py"), warm.__file__
calls = {"infonce_grad": 0, "channels": [], "cut": 0}
original_loss = warm.T.contrastive_loss
def contrastive_loss(*args, **kwargs):
    if torch.is_grad_enabled():
        calls["infonce_grad"] += 1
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
    original_cut(model)
    calls["cut"] += 1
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
    """The first subjects of a synthetic bank: every file warm.py --real --t1key t1_04 and the export read, validation
    linked as test, and made-up IDs."""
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


def job_flags(path, arms):
    """A job_train.sh's COMMON and each arm's EXTRA, --t1key changed to the stand-in's."""
    job = path.read_text()
    common = re.search(r"^COMMON=\((.*?)\)$", job, flags=re.M | re.S)[1].split()
    common[common.index("--t1key") + 1] = "t1_04"
    extra = {arm: flags.split() for arm, flags in re.findall(rf"^\s+([{arms}])\) EXTRA=\((.*?)\);", job, flags=re.M)}
    return common, extra


def env_for(trainer_dir, width_dir=None):
    path = [str(trainer_dir)] + ([str(width_dir)] if width_dir else []) + [
        str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
    return dict(os.environ, PYTHONPATH=":".join(path), OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
                PYTHONWARNINGS="ignore", CUDA_VISIBLE_DEVICES="", TRAINER=str(trainer_dir))


def train(work, trainer_dir, bank, name, flags, every=STEPS // 2):
    """One run through the instrumented driver: (log text, calls, start state)."""
    out, calls, start = work / f"run_{name}", work / f"calls_{name}.json", work / f"start_{name}.pt"
    cmd = [sys.executable, str(work / "driver.py"), str(bank), str(out), "cold", str(STEPS), str(every), *flags,
           "--seed", "42", "--device", "cpu"]
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                              env={**env_for(trainer_dir), "CHECK_OUT": str(calls), "CHECK_START": str(start)}, cwd=ROOT)
    text = log.read_text()
    if done.returncode != 0 or "DONE" not in text:
        raise SystemExit(f"{trainer_dir.name} {' '.join(flags)} failed (log {log}):\n" + text[-3000:])
    return out, text, json.loads(calls.read_text()), torch.load(start, map_location="cpu")


def refused(bank, out, flags, word):
    cmd = [sys.executable, str(HERE / "warm.py"), str(bank), str(out), "cold", "2", "1", *flags, "--seed", "42",
           "--device", "cpu"]
    done = subprocess.run(cmd, capture_output=True, text=True, env=env_for(HERE), cwd=ROOT)
    return done.returncode != 0 and word in (done.stderr + done.stdout) and not out.exists()


def states(run, name="model.pt"):
    s = torch.load(run / name, map_location="cpu")
    return s["model"], s["pool"]


def largest_gap(a, b):
    worst = 0.0
    for x, y in zip(states(a), states(b)):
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


def export(script_dir, script, run, out, width_dir):
    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, str(script_dir / script), str(out), str(run)], capture_output=True,
                          text=True, env=env_for(script_dir, width_dir), cwd=ROOT)
    if done.returncode != 0:
        raise SystemExit(f"export of {run} failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    return out / f"{run.name}.npz"


def checkpoint_folder(run, step, root):
    """job_train.sh's step-10,000 folder: the run's report and that checkpoint as model.pt."""
    f = root / f"{run.name}_step{step}"
    f.mkdir(parents=True)
    shutil.copy(run / "report.json", f / "report.json")
    shutil.copy(run / f"model_{step:05d}.pt", f / "model.pt")
    return f


def direct_codes(warm, run, bank, checkpoint=None):
    """The trained encoders on the clean validation scans, view by view, through this copy's loader."""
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


def readout_sees(warm, run):
    """(unchanged by in-block changes, unchanged by shuffled cells): the run's T1 readout on a random 64-channel map, and
    on the map changed (a) inside every 2 x 2 x 2 block with the block means kept, (b) with its cells shuffled."""
    _, model, _, _, _ = warm.load_ae_run(run, "cpu", trained=True)
    head = model.encoder.net[8:]
    g = torch.Generator().manual_seed(274)
    cells = EDGE // 16
    m = torch.randn(3, 64, cells, cells, cells, generator=g)
    noise = torch.randn(m.shape, generator=g)
    block = torch.nn.functional.avg_pool3d(noise, 2)
    within = noise - block.repeat_interleave(2, 2).repeat_interleave(2, 3).repeat_interleave(2, 4)
    order = torch.randperm(cells**3, generator=g)
    shuffled = m.flatten(2)[:, :, order].reshape(m.shape)
    with torch.no_grad():
        y, y_block, y_shuffle = head(m), head(m + within), head(shuffled)
    return float((y - y_block).abs().max()), float((y - y_shuffle).abs().max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("width", type=Path, help="the cluster's stage90/adni_width.py, copied")
    p.add_argument("work", type=Path)
    a = p.parse_args()
    if sha(STAGE267 / "warm.py") != WARM267 or sha(STAGE228 / "export228.py") != EXPORT228:
        raise SystemExit("stage 267's warm.py or stage 228's export228.py is not the expected one")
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

    say(f"copy {sha(HERE / 'warm.py')} export274 {sha(HERE / 'export274.py')} job_train.sh {sha(HERE / 'job_train.sh')}"
        f" | stage 267's copy {WARM267} export228 {EXPORT228} adni_width (cluster) {WIDTH} | stand-in training rows "
        f"{SIZES['train']}, steps {STEPS}")
    common267, extra267 = job_flags(STAGE267 / "job_train.sh", "R")
    common, extra = job_flags(HERE / "job_train.sh", "GS")
    r_flags = common267 + extra267["R"]
    same = (common == common267 and extra267["R"] == ["--cut-residual"]
            and extra == {"G": ["--cut-residual", "--readout", "grid3"], "S": ["--cut-residual", "--readout", "shared"]})
    say(f"job_train.sh: G and S are stage 267 R's flags plus --readout grid3 / shared: {check(same)}")

    # 1. Flat: this copy with R's flags equals stage 267's copy
    run267, _, calls267, start267 = train(a.work, STAGE267, bank, "R267", r_flags)
    run_r, text_r, calls_r, start_r = train(a.work, HERE, bank, "R274", r_flags)
    gap = largest_gap(run267, run_r)
    equal, rank_gap = same_history(history(run267), history(run_r))
    quiet = not re.search(r"^readout:", text_r, flags=re.M)
    say(f"flat (R's flags): largest difference from stage 267's copy {gap:.3g}; report history equal {equal} (effective "
        f"rank's largest relative gap {rank_gap:.1e}); no readout line {quiet}; batches with {calls_r['channels']} "
        f"channel(s); the InfoNCE with gradient at {calls_r['infonce_grad']} of {STEPS} steps")
    check(gap == 0.0 and equal and quiet and calls_r["channels"] == [1] and calls_r["infonce_grad"] == STEPS)

    # 2. G and S: R's convolutions at the start; the readout's weights; they train
    runs = {"R": run_r}
    convs = [k for k in start_r if re.match(r"encoder(_v1)?\.net\.[0246]\.", k)]
    for arm, readout in (("G", "grid3"), ("S", "shared")):
        run, text, calls, start = train(a.work, HERE, bank, arm, common + extra[arm])
        runs[arm] = run
        conv_equal = len(convs) == 16 and all(torch.equal(start[k], start_r[k]) for k in convs)
        head = {k: v for k, v in start.items() if k.startswith("encoder.net.") and int(k.split(".")[2]) >= 8}
        n_head = sum(v.numel() for v in head.values())
        line = re.search(rf"^readout: {readout}, ([0-9,]+) weights$", text, flags=re.M)
        want = READOUT_WEIGHTS[readout] if EDGE == 64 else None
        end, _ = states(run)
        moved = any(not torch.equal(end[k], start[k]) for k in convs)
        say(f"{arm}: the start's 16 convolution tensors are R's {conv_equal}; readout weights {n_head:,} (rules at edge "
            f"96: {'885,248' if readout == 'grid3' else '295,936'}; here edge {EDGE}: {want:,}); readout line "
            f"{line[0] if line else 'MISSING'}; batches with {calls['channels']} channel(s); the InfoNCE with gradient at "
            f"{calls['infonce_grad']} of {STEPS} steps; convolutions moved {moved}")
        check(conv_equal and n_head == want and line and int(line[1].replace(",", "")) == want
              and calls["channels"] == [1] and calls["infonce_grad"] == STEPS and moved and calls["cut"] == 1)

    # 3. What each readout can see
    sys.path.insert(0, str(HERE))
    import warm as warm274

    sys.path.remove(str(HERE))
    assert warm274.__file__ == str(HERE / "warm.py"), warm274.__file__
    sees = {arm: readout_sees(warm274, run) for arm, run in runs.items()}
    say("what the readout sees (largest code change: inside-block change with block means kept | cells shuffled): "
        + "; ".join(f"{arm} {b:.2g} | {s:.2g}" for arm, (b, s) in sees.items()))
    check(sees["G"][0] <= 1e-5 and sees["G"][1] > 1e-3 and sees["S"][1] <= 1e-5 and sees["S"][0] > 1e-3
          and sees["R"][0] > 1e-3 and sees["R"][1] > 1e-3)

    # 4. Refusals
    no_ae = common[:common.index("--backbone")]
    r1 = refused(bank, a.work / "refused1", no_ae + ["--readout", "grid3"], "--readout")
    r2 = refused(bank, a.work / "refused2", no_ae + ["--readout", "shared"], "--readout")
    say(f"refused: --readout grid3 without --backbone ae {r1}; --readout shared without it {r2}")
    check(r1 and r2)

    # 5. Exports, as job_train.sh makes them
    targets = [(f"{arm} final", export(HERE, "export274.py", run, a.work / "exports", width_dir), run, None)
               for arm, run in runs.items()]
    for arm in ("G", "S"):
        folder = checkpoint_folder(runs[arm], STEPS // 2, a.work / "runs_ckpt")
        targets.append((f"{arm} step {STEPS // 2}", export(HERE, "export274.py", folder, a.work / "exports_ckpt",
                                                           width_dir), runs[arm], runs[arm] / f"model_{STEPS // 2:05d}.pt"))
    for label, path, run, ckpt in targets:
        with np.load(path) as d:
            code = np.asarray(d["code_val"], dtype=np.float64)
            finite = all(np.isfinite(np.asarray(d[k], dtype=np.float64)).all() for k in d.files if k.startswith("code_"))
            ids = d["ids_val"].astype(str).tolist() == [f"standinval{i:03d}" for i in range(SIZES["val"])]
        want = np.stack(direct_codes(warm274, run, bank, ckpt))
        close = code.shape == (2, SIZES["val"], UNITS) and np.allclose(code, want, atol=1e-5, rtol=1e-4)
        say(f"export, {label}: codes {code.shape}, finite {finite}; equal to the trained encoders on clean scans "
            f"{close} (largest difference {float(np.abs(code - want).max()):.2g}); IDs in order {ids}")
        check(finite and close and ids)
    old = export(STAGE228, "export228.py", run_r, a.work / "exports228", width_dir)
    with np.load(old) as x, np.load(a.work / "exports" / f"{run_r.name}.npz") as y:
        same_export = all(np.array_equal(x[k], y[k]) for k in x.files if k.startswith(("code_", "ids_")))
    say(f"export on R's run: export274 gives stage 228's export228 codes and IDs exactly {same_export}")
    check(same_export)

    say("CHECK COPY 274 " + ("PASSES" if ok else "FAILS"))
    (HERE / "check_copy274.txt").write_text("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
