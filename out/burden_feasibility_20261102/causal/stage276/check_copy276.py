"""Stage 276's copy and export check (gate C; rules in causal/stage276/NOTES.md), on the PC, CPU only (the loader also on
the GPU), on a synthetic stand-in bank (no ADNI data): the first 64 training and 32 validation subjects of
bank_causal_nofield_fixedpos at 64^3 as the main bank, training subjects 64-95 as an extra bank of scans only (and a
second with residuals, for stage 246's JoinedBank), made-up subject IDs.

  1. Off: stage 267's copy (cee2a4d38d02) with R's flags and this copy with R's flags leave the same weights to the
     last bit and the same report history (effective rank within 1e-5 relative, as stage 267's check); so does this
     copy with this stage's COMMON (R's flags and --resume), which also writes resume.pt.
  2. Loader: Bank.images equals stage 267's on CPU and GPU, with and without residuals, for unsorted draws; JoinedBank
     over two banks with residuals equals stage 246's (2 mm-style extra bank).
  3. Resume: A1's flags (fifth convolution, extra bank, kept list), --code-batches 2: a run trained to step 4 and
     resumed to 6 equals the run trained to 6 without stopping (every weight, every checkpoint, the history).
  4. Extra bank: A2's flags log the extra bank's rows, its digest (recomputed here from the two scan arrays), the kept
     list's length and sha256, and 64 + kept training rows; training batches read kept extra rows only and also main
     rows; refused: a kept list out of order, a residual run without residual arrays, --extra-keep alone.
  5. Fifth convolution: the state holds the fifth convolution (net.8) and a linear map of 64 x 2^3 inputs at edge 64;
     at edge 192 the map is 6^3 and the linear map 13,824 -> 512; --fifth-conv without --backbone ae is refused.
  6. Export (job_train.sh's commands: export276.py with this warm.py, the cluster's adni_width.py 04369a9e05ec): every
     arm's checkpoint export gives finite 512-unit codes equal to the trained encoders on clean scans, IDs in order; an
     R-flag run exports the same codes through stage 228's export228.py (stage 267's exporter).

  ~/miniconda3/envs/monai_env/bin/python causal/stage276/check_copy276.py SOURCE_BANK ADNI_WIDTH_CLUSTER WORKDIR

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. (each run
sets its own trainer path). Writes check_copy276.txt beside this file. Stage 267's check_copy267.py, adapted.
"""

import argparse
import hashlib
import importlib.util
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
ROOT = HERE.parents[3]
D = HERE.parents[1]
STAGE267, STAGE246, STAGE228 = HERE.parent / "stage267", HERE.parent / "stage246", HERE.parent / "stage228"
WARM267, WARM228, EXPORT228, WIDTH = "cee2a4d38d02", "9a37181e57fe", "e39d2e2c8bc3", "04369a9e05ec"
SIZES = {"train": 64, "val": 32}
EXTRA_FROM, EXTRA_ROWS = 64, 32
DROP = (5, 6, 20)  # the stand-in kept list leaves these extra rows out
STEPS, EVERY = 6, 2
THREADS = "4"
RANK_TOL = 1e-5
LINES = []

DRIVER = r"""
import json, os, sys
sys.path.insert(0, os.environ["STAGE276"])
import numpy as np, warm
assert warm.__file__ == os.path.join(os.environ["STAGE276"], "warm.py"), warm.__file__
calls = {"kept_rows": [], "main_rows": 0}
original_kept = warm.KeptBank.images
def kept_images(self, indices, device):
    calls["kept_rows"] += [int(r) for r in self.rows[np.asarray(indices, dtype=np.int64)]]
    return original_kept(self, indices, device)
warm.KeptBank.images = kept_images
original_joined = warm.JoinedBank.images
def joined_images(self, indices, device):
    rows = self.order[np.asarray(indices, dtype=np.int64)]
    calls["main_rows"] += int((rows < len(self.parts[0])).sum())
    return original_joined(self, indices, device)
warm.JoinedBank.images = joined_images
sys.argv = [warm.__file__] + sys.argv[1:]
try:
    warm.main()
finally:
    calls["kept_rows"] = sorted(set(calls["kept_rows"]))
    with open(os.environ["CHECK_OUT"], "w") as f:
        json.dump(calls, f)
"""


def say(line):
    print(line, flush=True)
    LINES.append(line)


def sha(path, n=12):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def stand_in(source, out):
    """Main bank: every file warm.py --real [--residual] --t1key t1_04 and the export read, validation linked as test.
    extra/: training subjects 64-95, scans only. extra_res/: the same with residuals. keep.npy: the kept list."""
    out.mkdir(parents=True, exist_ok=True)
    keys = ("t1_04", "flair", "t1_04_res", "flair_res")
    for split, n in SIZES.items():
        for key in keys:
            np.save(out / f"{split}_{key}.npy", np.asarray(np.load(source / f"{split}_{key}.npy", mmap_mode="r")[:n]))
    for key in keys:
        shutil.copy(out / f"val_{key}.npy", out / f"test_{key}.npy")
    for split in ("train", "val", "test"):
        n = np.load(out / f"{split}_t1_04.npy", mmap_mode="r").shape[0]
        np.save(out / f"{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))
    for name, keys_here in (("extra", keys[:2]), ("extra_res", keys)):
        x = out.parent / name
        x.mkdir()
        for key in keys_here:
            rows = np.load(source / f"train_{key}.npy", mmap_mode="r")[EXTRA_FROM: EXTRA_FROM + EXTRA_ROWS]
            np.save(x / f"train_{key}.npy", np.asarray(rows))
        np.save(x / "train_ids.npy", np.asarray([f"standinextra{i:03d}" for i in range(EXTRA_ROWS)]))
    keep = np.asarray([r for r in range(EXTRA_ROWS) if r not in DROP], dtype=np.int64)
    np.save(out.parent / "keep.npy", keep)
    return out


def job_flags(bank, x2, x1, keep):
    """job_train.sh's COMMON and each arm's EXTRA, --t1key changed to the stand-in's and its paths to the stand-in's."""
    job = (HERE / "job_train.sh").read_text()
    common = re.search(r"^COMMON=\((.*?)\)$", job, flags=re.M | re.S)[1].split()
    common[common.index("--t1key") + 1] = "t1_04"
    paths = {'"$X2"': str(x2), '"$X1"': str(x1), '"$KEEP"': str(keep)}
    extra = {arm: [paths.get(f, f) for f in flags.split()]
             for arm, flags in re.findall(r"^\s+(A2|R1|A1)\) BANK=.*?EXTRA=\((.*?)\)$", job, flags=re.M)}
    return common, extra


def flags_267():
    job = (STAGE267 / "job_train.sh").read_text()
    common = re.search(r"^COMMON=\((.*?)\)$", job, flags=re.M | re.S)[1].split()
    common[common.index("--t1key") + 1] = "t1_04"
    extra = dict(re.findall(r"^\s+([VKWR])\) EXTRA=\((.*?)\);", job, flags=re.M))
    return common + extra["R"].split()


def env_for(trainer_dir, width_dir=None):
    path = [str(trainer_dir)] + ([str(width_dir)] if width_dir else []) + [
        str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
    return dict(os.environ, PYTHONPATH=":".join(path), OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
                PYTHONWARNINGS="ignore", CUDA_VISIBLE_DEVICES="", STAGE276=str(HERE))


def train(script, trainer_dir, bank, out, flags, steps=STEPS, every=EVERY, extra_env=None, append=False):
    cmd = [sys.executable, str(script), str(bank), str(out), "cold", str(steps), str(every), *flags,
           "--seed", "42", "--device", "cpu"]
    log = out.with_suffix(".log")
    with open(log, "a" if append else "w") as f:
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**env_for(trainer_dir), **(extra_env or {})},
                              cwd=ROOT)
    text = log.read_text()
    if done.returncode != 0 or not text.rstrip().endswith("DONE"):
        raise SystemExit(f"{script} {' '.join(flags)} failed (log {log}):\n" + text[-3000:])
    return text


def refused(bank, out, flags, word):
    cmd = [sys.executable, str(HERE / "warm.py"), str(bank), str(out), "cold", "2", "1", *flags, "--seed", "42",
           "--device", "cpu"]
    done = subprocess.run(cmd, capture_output=True, text=True, env=env_for(HERE), cwd=ROOT)
    return done.returncode != 0 and word in (done.stderr + done.stdout) and not out.exists()


def states(run, name="model.pt"):
    s = torch.load(run / name, map_location="cpu")
    return s["model"], s["pool"]


def largest_gap(a, b, name_a="model.pt", name_b="model.pt"):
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


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def export(run, out, width_dir, exporter_dir, script):
    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, str(exporter_dir / script), str(out), str(run)], capture_output=True,
                          text=True, env=env_for(exporter_dir, width_dir), cwd=ROOT)
    if done.returncode != 0:
        raise SystemExit(f"export of {run} failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    return out / f"{run.name}.npz"


def checkpoint_folder(run, step, root):
    """job_train.sh's export folder: the run's report and that checkpoint as model.pt."""
    f = root / f"{run.name}_step{step}"
    f.mkdir(parents=True)
    shutil.copy(run / "report.json", f / "report.json")
    shutil.copy(run / f"model_{step:05d}.pt", f / "model.pt")
    return f


def direct_codes(warm, run, bank):
    _, model, pool, residual, _ = warm.load_ae_run(run, "cpu", trained=True)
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
    if sha(STAGE267 / "warm.py") != WARM267:
        raise SystemExit("stage 267's warm.py is not cee2a4d38d02")
    if sha(STAGE228 / "warm.py") != WARM228 or sha(STAGE228 / "export228.py") != EXPORT228:
        raise SystemExit("stage 228's warm.py or export228.py is not the expected one")
    if sha(a.width) != WIDTH:
        raise SystemExit(f"{a.width} is not the cluster's adni_width.py {WIDTH}")
    if a.work.exists():
        shutil.rmtree(a.work)
    a.work.mkdir(parents=True)
    bank = stand_in(a.source, a.work / "bank")
    x_scan, x_res, keep = a.work / "extra", a.work / "extra_res", a.work / "keep.npy"
    width_dir = a.work / "stage90"
    width_dir.mkdir()
    shutil.copy(a.width, width_dir / "adni_width.py")
    (a.work / "driver.py").write_text(DRIVER)
    common, extra = job_flags(bank, x_scan, x_scan, keep)
    r267 = flags_267()
    ok = {}
    say(f"copy {sha(HERE / 'warm.py')} export276 {sha(HERE / 'export276.py')} job_train.sh {sha(HERE / 'job_train.sh')}"
        f" | stage 267's copy {WARM267} | stage 228's export228 {EXPORT228} adni_width (cluster) {WIDTH} | stand-in"
        f" training rows {SIZES['train']}, extra rows {EXTRA_ROWS} (kept {EXTRA_ROWS - len(DROP)}), steps {STEPS}")
    say(f"arm flags: COMMON {' '.join(common)} | " + " | ".join(f"{k} {' '.join(v)}" for k, v in extra.items()))
    expected_common = r267 + ["--resume"]
    ok["job"] = sorted(common) == sorted(expected_common) and set(extra) == {"A2", "R1", "A1"}
    say(f"job_train.sh: COMMON is stage 267's R flags plus --resume: {ok['job']}")

    # 1. Off.
    ref = a.work / "run267_R"
    train(STAGE267 / "warm.py", STAGE267, bank, ref, r267)
    gaps = {}
    for name, flags in (("R flags", r267), ("COMMON", common)):
        run = a.work / f"run276_{name.replace(' ', '_')}"
        train(HERE / "warm.py", HERE, bank, run, flags)
        equal, rank_gap = same_history(history(ref), history(run))
        gaps[name] = (largest_gap(ref, run), equal, rank_gap, (run / "resume.pt").exists())
    ok["off"] = all(g[0] == 0 and g[1] for g in gaps.values()) and gaps["COMMON"][3] and not gaps["R flags"][3]
    say("off: " + "; ".join(f"{k}: largest difference from stage 267's copy {g[0]:.3g}, history equal {g[1]} (rank gap "
                            f"{g[2]:.2g}), resume.pt {g[3]}" for k, g in gaps.items()) + f" -> {ok['off']}")

    # 2. Loader.
    sys.path[:0] = [str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
    os.environ["PYTHONWARNINGS"] = "ignore"
    w276 = module("warm276", HERE / "warm.py")
    w267 = module("warm267", STAGE267 / "warm.py")
    w246 = module("warm246", STAGE246 / "warm.py")
    rng = np.random.default_rng(276)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    loader = []
    for residual in (False, True):
        b276 = w276.Bank(str(bank), "train", "t1_04", residual=residual, real=True)
        b267 = w267.Bank(str(bank), "train", "t1_04", residual=residual, real=True)
        for device in devices:
            for _ in range(5):
                idx = rng.choice(len(b276), 16, replace=False)
                loader.append(torch.equal(b276.images(idx, device), b267.images(idx, device)))
    j276 = w276.JoinedBank(w276.Bank(str(bank), "train", "t1_04", residual=True, real=True),
                           w276.Bank(str(x_res), "train", "t1_04", residual=True, real=True))
    j246 = w246.JoinedBank(w246.Bank(str(bank), "train", "t1_04", residual=True, real=True),
                           w246.Bank(str(x_res), "train", "t1_04", residual=True, real=True))
    joined = [bool((j276.order == j246.order).all()) and len(j276) == len(j246) == SIZES["train"] + EXTRA_ROWS]
    for device in devices:
        for _ in range(5):
            idx = rng.choice(len(j276), 16, replace=False)
            joined.append(torch.equal(j276.images(idx, device), j246.images(idx, device)))
    ok["loader"] = all(loader) and all(joined)
    say(f"loader: Bank.images equal to stage 267's in {sum(loader)} of {len(loader)} draws ({', '.join(devices)}; with"
        f" and without residuals); JoinedBank order and images equal to stage 246's in {sum(joined)} of {len(joined)}"
        f" -> {ok['loader']}")

    # 3. Resume (A1's flags, code batches every 2 steps).
    flags_a1 = common + extra["A1"]
    flags_a1[flags_a1.index("--code-batches") + 1] = str(EVERY)
    whole, part = a.work / "run276_A1_whole", a.work / "run276_A1_part"
    train(HERE / "warm.py", HERE, bank, whole, flags_a1)
    train(HERE / "warm.py", HERE, bank, part, flags_a1, steps=4)
    text = train(HERE / "warm.py", HERE, bank, part, flags_a1, append=True)
    resumed = "resumed after step 4 from resume.pt" in text
    per_step = {s: largest_gap(whole, part, f"model_{s:05d}.pt", f"model_{s:05d}.pt") for s in (2, 4, 6)}
    equal, rank_gap = same_history(history(whole), history(part))
    final_resume = torch.load(part / "resume.pt", map_location="cpu", weights_only=False)["step"] == STEPS
    ok["resume"] = resumed and all(g == 0 for g in per_step.values()) and equal and final_resume
    say(f"resume: the resumed run's line {resumed}; largest difference from the uninterrupted run at steps 2, 4, 6:"
        f" {', '.join(f'{g:.3g}' for g in per_step.values())}; history equal {equal} (rank gap {rank_gap:.2g});"
        f" resume.pt at step {STEPS} {final_resume} -> {ok['resume']}")
    no_ae = [f for f in r267 if f not in ("--backbone", "ae", "--cut-residual")]
    ok["resume_refused"] = refused(bank, a.work / "refused_resume", no_ae + ["--resume"], "--resume")

    # 4. Extra bank (A2's flags).
    flags_a2 = common + extra["A2"]
    run_a2 = a.work / "run276_A2"
    calls_path = a.work / "calls_A2.json"
    text = train(a.work / "driver.py", HERE, bank, run_a2, flags_a2, extra_env={"CHECK_OUT": str(calls_path)})
    calls = json.loads(calls_path.read_text())
    combined = hashlib.sha256("".join(sha(x_scan / f, 64) for f in ("train_t1_04.npy", "train_flair.npy")).encode()
                              ).hexdigest()
    kept = EXTRA_ROWS - len(DROP)
    line = (f"extra bank: {EXTRA_ROWS} rows from {x_scan} (sha256 {combined}); kept {kept} from {keep} (sha256"
            f" {sha(keep, 64)}); training set {SIZES['train']} + {kept} = {SIZES['train'] + kept} rows, order seed 246")
    report = json.loads((run_a2 / "report.json").read_text())
    ok["extra"] = (line in text.splitlines() and report["extra_bank"]["kept"] == kept
                   and set(calls["kept_rows"]) <= set(np.load(keep).tolist()) and len(calls["kept_rows"]) > 0
                   and not set(calls["kept_rows"]) & set(DROP) and calls["main_rows"] > 0)
    say(f"extra bank: the log names it as expected {line in text.splitlines()}; report kept"
        f" {report['extra_bank']['kept']}; batches read {len(calls['kept_rows'])} distinct kept extra rows (none dropped:"
        f" {not set(calls['kept_rows']) & set(DROP)}) and {calls['main_rows']} main rows -> {ok['extra']}")
    bad = a.work / "bad_keep.npy"
    np.save(bad, np.asarray([3, 1, 2]))
    ok["extra_refused"] = (
        refused(bank, a.work / "refused_order", common + ["--extra-bank", str(x_scan), "--extra-keep", str(bad)],
                "ascending")
        and refused(bank, a.work / "refused_res", [f for f in common if f != "--cut-residual"] + ["--residual",
                    "--extra-bank", str(x_scan)], "has no train_t1_04_res.npy")
        and refused(bank, a.work / "refused_keep", common + ["--extra-keep", str(keep)], "--extra-keep needs")
    )
    say(f"refused: an unordered kept list, a residual run on a scan-only extra bank, --extra-keep alone, --resume"
        f" without --backbone ae: {ok['extra_refused'] and ok['resume_refused']}")

    # 5. Fifth convolution.
    s = torch.load(whole / "model.pt", map_location="cpu")["model"]
    fifth_here = ("encoder.net.8.weight" in s and tuple(s["encoder.net.8.weight"].shape) == (64, 64, 4, 4, 4)
                  and tuple(s["encoder.net.11.weight"].shape) == (512, 64 * 2**3))
    net = w276.FlatEncoder(1, 192, 512, True).net
    with torch.no_grad():
        mapped = tuple(net[:-2](torch.zeros(1, 1, 192, 192, 192)).shape)
    ok["fifth"] = (fifth_here and mapped == (1, 64, 6, 6, 6) and net[-1].in_features == 13824
                   and "fifth convolution: the map is 2^3 cells of 64 channels" in (whole.with_suffix(".log")).read_text()
                   and refused(bank, a.work / "refused_fifth", no_ae + ["--fifth-conv"], "--fifth-conv"))
    say(f"fifth convolution: at edge 64 net.8 (64, 64, 4, 4, 4) and a linear map of 512 inputs {fifth_here}; at edge 192"
        f" the map is {mapped[1:]} and the linear map {net[-1].in_features} -> 512; refused without --backbone ae"
        f" -> {ok['fifth']}")

    # 6. Export.
    run_r1 = a.work / "run276_R1"
    train(HERE / "warm.py", HERE, bank, run_r1, common + extra["R1"])
    targets = {"A2": run_a2, "R1": run_r1, "A1": whole}
    exports = []
    for arm, run in targets.items():
        folder = checkpoint_folder(run, 4, a.work / "ckpt")
        path = export(folder, a.work / "exports", width_dir, HERE, "export276.py")
        with np.load(path) as d:
            code, ids = d["code_val"], d["ids_val"]
        direct = direct_codes(w276, folder, bank)
        finite = bool(np.isfinite(code).all()) and code.shape == (2, SIZES["val"], 512)
        equal_codes = max(float(np.abs(code[v] - direct[v]).max()) for v in range(2))
        ids_ok = list(ids) == [f"standinval{i:03d}" for i in range(SIZES["val"])]
        exports.append(finite and equal_codes < 1e-5 and ids_ok)
        say(f"export, {arm} step 4: codes {code.shape}, finite {finite}; largest difference from the trained encoders"
            f" on clean scans {equal_codes:.2g}; IDs in order {ids_ok}")
    run_r = a.work / "run276_R_flags"
    mine = export(run_r, a.work / "exports_r276", width_dir, HERE, "export276.py")
    theirs = export(run_r, a.work / "exports_r228", width_dir, STAGE228, "export228.py")
    with np.load(mine) as m, np.load(theirs) as t:
        same_export = all(np.array_equal(m[k], t[k]) for k in t.files if k.startswith("code_"))
    ok["export"] = all(exports) and same_export
    say(f"export: an R-flag run's codes through export276.py equal export228.py's: {same_export} -> {ok['export']}")

    passed = all(ok.values())
    say(("CHECK COPY 276 PASSES" if passed else "CHECK COPY 276 FAILS") + f" ({', '.join(k for k, v in ok.items() if not v)})")
    (HERE / "check_copy276.txt").write_text("\n".join(LINES) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
