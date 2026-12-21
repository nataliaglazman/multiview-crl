"""Stage 288's build check (rules in causal/stage288/NOTES.md), on the PC, CPU only, on synthetic stand-ins (no ADNI
data).

  1. The contrastive ladder: stage 267's trainer copy (cee2a4d38d02) with this stage's job_train.sh flags at 8 and 16
     units (and 512, the rung it is read against) on the first 64 training and 64 validation subjects of
     bank_causal_nofield_fixedpos at 64^3 (made-up IDs; validation copied as test), 6 steps, a checkpoint every 2:
     the job's report check passes (content units, cut residual, backbone), its curve script writes every evaluation,
     and every checkpoint exported the job's way (stage 228's export228.py through a link to the checkpoint) gives
     finite codes of the run's width equal to the trained encoders on clean scans, records its step and keeps the IDs
     in order.
  2. Gate G_C on those runs: score288's InfoNCE on the exported validation codes, in the trainer's consecutive batches
     of 32, equals the held-out loss the trainer logged at every checkpoint within 1e-4.
  3. The autoencoder: stage 175's train_ae.py (d78e55d1917a) at 8 units for three epochs on a 96^3 stand-in (the
     synthetic scans padded), and ae_loss288.py's recomputed validation loss equals training.json's within 1e-4
     (gate G_A); its export holds 8-unit codes and the IDs.

  ~/miniconda3/envs/monai_env/bin/python causal/stage288/check288.py SOURCE_BANK ADNI_WIDTH_CLUSTER WORKDIR

Run from the repo root. Writes check288.txt beside this file. Stage 267's check_copy267.py, adapted.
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
ROOT = HERE.parents[3]
D = HERE.parents[1]
STAGE267, STAGE228, STAGE175 = HERE.parent / "stage267", HERE.parent / "stage228", HERE.parent / "stage175"
WARM267, WARM228, EXPORT228, WIDTH, TRAIN_AE = "cee2a4d38d02", "9a37181e57fe", "e39d2e2c8bc3", "04369a9e05ec", "d78e55d1917a"
SIZES = {"train": 64, "val": 64}
WIDTHS = (8, 16, 512)
STEPS, EVERY = 6, 2
THREADS = "4"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def stand_in(source, out):
    out.mkdir(parents=True, exist_ok=True)
    for split, n in SIZES.items():
        for key in ("t1_04", "flair"):
            np.save(out / f"{split}_{key}.npy", np.asarray(np.load(source / f"{split}_{key}.npy", mmap_mode="r")[:n]))
    for key in ("t1_04", "flair"):
        shutil.copy(out / f"val_{key}.npy", out / f"test_{key}.npy")
    for split in ("train", "val", "test"):
        n = np.load(out / f"{split}_t1_04.npy", mmap_mode="r").shape[0]
        np.save(out / f"{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))
    return out


def ae_stand_in(source, out, sizes=None):
    """train_ae.py's layout at --edge 96: {split}_{t1,flair}.npy float16 (n, 96, 96, 96), the 64^3 scans padded."""
    sizes = sizes or {"train": 40, "val": 16, "test": 16}
    out.mkdir(parents=True, exist_ok=True)
    for split, n in sizes.items():
        src = "val" if split == "test" else split
        for view, key in (("t1", "t1_04"), ("flair", "flair")):
            x = np.asarray(np.load(source / f"{src}_{key}.npy", mmap_mode="r")[:n], dtype=np.float32)
            np.save(out / f"{split}_{view}.npy", np.pad(x, ((0, 0), (16, 16), (16, 16), (16, 16))).astype(np.float16))
        np.save(out / f"{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))
    return out


def job_flags(width):
    """This stage's job_train.sh COMMON and EXTRA at one width, --t1key changed to the stand-in's."""
    job = (HERE / "job_train.sh").read_text()
    common = re.search(r"^COMMON=\((.*?)\)$", job, flags=re.M | re.S)[1].replace('"$WIDTH"', str(width)).split()
    extra = re.search(r"^EXTRA=\((.*?)\)$", job, flags=re.M)[1].split()
    common[common.index("--t1key") + 1] = "t1_04"
    return common + extra


def snippets():
    """The job's two inline Python scripts: the report check and the curve writer."""
    job = (HERE / "job_train.sh").read_text()
    return re.findall(r"<<'EOF'\n(.*?)\nEOF\n", job, flags=re.S)


def env_for(*dirs):
    path = [str(x) for x in dirs] + [str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
    return dict(os.environ, PYTHONPATH=":".join(path), OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
                PYTHONWARNINGS="ignore", CUDA_VISIBLE_DEVICES="")


def train(bank, out, width):
    cmd = [sys.executable, str(STAGE267 / "warm.py"), str(bank), str(out), "cold", str(STEPS), str(EVERY),
           *job_flags(width), "--seed", "42", "--device", "cpu"]
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env_for(STAGE267), cwd=ROOT)
    text = log.read_text()
    if done.returncode != 0 or "DONE" not in text:
        raise SystemExit(f"width {width} failed (log {log}):\n" + text[-3000:])
    return text


def direct_codes(run, bank, checkpoint):
    """The trained encoders at one checkpoint applied to the clean validation scans (stage 267's check)."""
    sys.path.insert(0, str(STAGE228))
    import warm as warm228

    assert warm228.__file__ == str(STAGE228 / "warm.py"), warm228.__file__
    _, model, pool, residual, _ = warm228.load_ae_run(run, "cpu", trained=True)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state["model"])
    pool.load_state_dict(state["pool"])
    val = warm228.Bank(str(bank), "val", "t1_04", None, residual, real=True)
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
    for path, want in ((STAGE267 / "warm.py", WARM267), (STAGE228 / "warm.py", WARM228),
                       (STAGE228 / "export228.py", EXPORT228), (a.width, WIDTH), (STAGE175 / "train_ae.py", TRAIN_AE)):
        if sha(path) != want:
            raise SystemExit(f"{path} is not {want}")
    for path in (ROOT, ROOT / "out/regional_pilot_20261028/shim", D):  # stage 228's loader, imported in-process
        sys.path.insert(0, str(path))
    if a.work.exists():
        shutil.rmtree(a.work)
    a.work.mkdir(parents=True)
    bank = stand_in(a.source, a.work / "bank")
    width_dir = a.work / "stage90"
    width_dir.mkdir()
    shutil.copy(a.width, width_dir / "adni_width.py")
    sys.path.insert(0, str(HERE))
    import score288

    lines, ok = [], True

    def say(text):
        lines.append(text)
        print(text, flush=True)

    def check(flag):
        nonlocal ok
        ok &= bool(flag)
        return bool(flag)

    say(f"job_train.sh {sha(HERE / 'job_train.sh')} score288.py {sha(HERE / 'score288.py')} ae_loss288.py "
        f"{sha(HERE / 'ae_loss288.py')} | stage 267's trainer {WARM267}, stage 228's export {EXPORT228}, adni_width "
        f"(cluster) {WIDTH}, train_ae {TRAIN_AE} | stand-in rows {SIZES}, steps {STEPS}, every {EVERY}")
    report_check, curve_script = snippets()
    say(f"job flags at 8 units: {' '.join(job_flags(8))}")
    check("--cut-residual" in job_flags(8) and job_flags(8)[job_flags(8).index("--content-units") + 1] == "8"
          and "--residual" not in job_flags(8))
    for width in WIDTHS:
        run = a.work / f"run_c{width}"
        text = train(bank, run, width)
        scan = bool(re.search(r"^input: the scan alone", text, flags=re.M))
        rc = subprocess.run([sys.executable, "-c", report_check, str(run / "report.json"), str(width)],
                            capture_output=True, text=True)
        cv = subprocess.run([sys.executable, "-c", curve_script, str(run / "report.json"), str(a.work / f"c{width}.json")],
                            capture_output=True, text=True)
        curve = json.loads((a.work / f"c{width}.json").read_text())["curve"] if cv.returncode == 0 else []
        say(f"width {width}: trained; scan-only line {scan}; report check {rc.returncode == 0} ({rc.stdout.strip()}"
            f"{rc.stderr.strip()[-200:]}); curve script {cv.returncode == 0}: {len(curve)} evaluations, steps "
            f"{[r['step'] for r in curve]}, effective rank kept {all('effective_rank' in r for r in curve)}")
        check(scan and rc.returncode == 0 and cv.returncode == 0
              and [r["step"] for r in curve] == list(range(0, STEPS + 1, EVERY)))
        logged = {r["step"]: r["heldout_loss"] for r in curve}
        for step in range(EVERY, STEPS + 1, EVERY):
            folder = a.work / "ckpt" / f"run_c{width}_step{step}"
            folder.mkdir(parents=True)
            shutil.copy(run / "report.json", folder / "report.json")
            os.symlink(run / f"model_{step:05d}.pt", folder / "model.pt")
            exports = a.work / "exports"
            done = subprocess.run([sys.executable, str(STAGE228 / "export228.py"), str(exports), str(folder)],
                                  capture_output=True, text=True, env=env_for(STAGE228, width_dir), cwd=ROOT)
            out = exports / f"{folder.name}.npz"
            if done.returncode != 0 or not out.exists():
                say(f"width {width} step {step}: export FAILED: {(done.stdout + done.stderr)[-1500:]}")
                check(False)
                continue
            with np.load(out) as d:
                meta = json.loads(str(d["meta"]))
                code = {k: d[f"code_{k}"] for k in ("train", "val", "test")}
                ids = d["ids_val"].astype(str).tolist()
            direct = direct_codes(run, bank, run / f"model_{step:05d}.pt")
            gap = max(float(np.abs(code["val"][v] - direct[v]).max()) for v in range(2))
            shapes = {k: c.shape for k, c in code.items()}
            finite = all(np.isfinite(c).all() for c in code.values())
            g_c = abs(score288.consecutive_loss(code["val"][0].astype(np.float64), code["val"][1].astype(np.float64))
                      - logged[step])
            right = (meta["step"] == step and all(c.shape[0] == 2 and c.shape[2] == width for c in code.values())
                     and finite and gap == 0.0 and ids == [f"standinval{i:03d}" for i in range(SIZES["val"])])
            say(f"width {width} step {step}: export records step {meta['step']}; codes {shapes}, finite {finite}; equal to "
                f"the trained encoders on clean scans (largest difference {gap:.3g}); IDs in order "
                f"{ids[:1] + ids[-1:]}; gate G_C: |scorer − logged| = {g_c:.2e} (logged {logged[step]:.6f})")
            check(right and g_c <= score288.TOL_LOSS)
    # 3. The autoencoder at 8 units.
    ae_bank = ae_stand_in(a.source, a.work / "ae_bank")
    ae_run = a.work / "ae96_u8_s42"
    env = env_for(STAGE175)
    done = subprocess.run([sys.executable, str(STAGE175 / "train_ae.py"), str(ae_bank), str(ae_run), "--edge", "96",
                           "--units", "8", "--seed", "42", "--max-epochs", "3", "--patience", "1", "--device", "cpu"],
                          capture_output=True, text=True, env=env, cwd=ROOT)
    say(f"autoencoder at 8 units: train_ae.py exit {done.returncode}; " + " | ".join(
        x for x in done.stdout.splitlines() if x.startswith(("t1", "flair"))))
    check(done.returncode == 0)
    loss = subprocess.run([sys.executable, str(HERE / "ae_loss288.py"), str(ae_bank), str(a.work / "ae_losses.json"),
                           str(ae_run), "--device", "cpu"], capture_output=True, text=True, env=env, cwd=ROOT)
    rec = json.loads((a.work / "ae_losses.json").read_text())["ae96_u8_s42"] if loss.returncode == 0 else None
    if rec is None:
        say(f"ae_loss288.py FAILED: {(loss.stdout + loss.stderr)[-1500:]}")
        check(False)
    else:
        v = rec["views"]
        gaps = {x: v[x]["val_gap"] for x in v}
        say(f"ae_loss288.py: units {rec['units']}; gate G_A gaps {gaps}; test losses "
            + ", ".join(f"{x} {v[x]['test']:.5f}" for x in v) + "; stopped " + ", ".join(v[x]["stopped"] for x in v))
        check(rec["units"] == 8 and max(gaps.values()) <= score288.TOL_LOSS)
        with np.load(ae_run / "trained.npz") as d:
            shapes = {k: d[k].shape for k in d.files if k.startswith("code_")}
            ids = d["ids_val"].astype(str).tolist()
        say(f"autoencoder export: {shapes}; IDs {ids[:1] + ids[-1:]}")
        check(all(s[0] == 2 and s[2] == 8 for s in shapes.values()) and ids[0] == "standinval000")
    say("CHECK 288 PASSES" if ok else "CHECK 288 FAILS")
    (HERE / "check288.txt").write_text("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
