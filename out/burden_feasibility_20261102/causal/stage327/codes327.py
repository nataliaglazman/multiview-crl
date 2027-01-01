"""Stage 327 (rules: causal/stage327/NOTES.md): the codes of stage 319's saved checkpoints, on the CPU. No training.

  python codes327.py OUT --runs DIR --bank BANK --far VISITS --near VISITS [--workers 4] [--threads 4]

For each run of stage 319 (arms S and F, seeds 42, 1, 2) and each checkpoint: every person of the one-visit bank, and both
visits of the two-visit banks (far: stage 319's, near: near327.py's). The network, its loading and the reading of the scans
are stage 228's and stage 319's, unchanged. One file a checkpoint, OUT/ARM_sSEED_STEP.npz (per-person codes: they stay on the
cluster); finished files are skipped, so a stopped job continues.
"""

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ARMS = ("S", "F")
SEEDS = tuple(int(s) for s in os.environ.get("S327_SEEDS", "42 1 2").split())  # the two variables are for the mock run only
STEPS = tuple(int(s) for s in os.environ.get("S327_STEPS", " ".join(map(str, range(250, 6001, 250)))).split())  # both arms' stops are among them
NAME = "adni_visits_{arm}_codebatch_predict0_c512_10k_j3_aeenc_scanonly_s{seed}"
SPLITS = ("train", "val", "test")


def jobs():
    """(arm, seed, step); the untrained network of a seed is the same in both arms, so it is read once, as arm S's step 0."""
    return [(arm, seed, step) for seed in SEEDS for arm in ARMS for step in ((0,) if arm == "S" else ()) + STEPS]


def file_of(out, arm, seed, step):
    return Path(out) / f"{arm}_s{seed}_{step:05d}.npz"


def good(path):
    try:
        with np.load(path) as z:
            return all(np.isfinite(z[k]).all() for k in z.files if k.startswith("code")) and "done" in z.files
    except Exception:
        return False


def one(job):
    a, (arm, seed, step) = job
    import torch

    torch.set_num_threads(a.threads)
    import pair319 as P
    import warm

    if not warm.__file__.endswith("/stage228/warm.py"):
        raise SystemExit(f"REFUSED: the export needs stage 228's warm.py, got {warm.__file__}")
    out = file_of(a.out, arm, seed, step)
    if good(out):
        return f"{out.name} was there"
    t0, name = time.time(), NAME.format(arm=arm, seed=seed)
    run, folder = Path(a.runs) / name, Path(a.out) / "ckpt" / f"{name}_step{step:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run / "report.json", folder / "report.json")
    if step:
        link = folder / "model.pt"
        link.unlink(missing_ok=True)
        link.symlink_to((run / f"model_{step:05d}.pt").resolve(strict=True))
    device = torch.device("cpu")
    report, model, pool, residual, got = warm.load_ae_run(folder, device, trained=step > 0)
    if got != step or residual or f"_visits_{arm}_" not in report["args"]["out"] or report["args"]["seed"] != str(seed):
        raise SystemExit(f"REFUSED: {folder} holds step {got} of {report['args']['out']}")

    class Fixed(warm.Bank):  # one visit, both scans, every person of a two-visit bank (as pair319.export reads them)
        def __init__(self, visits, visit):
            self.visits, self.visit, self.n = visits, visit, len(visits.rows)

        def images(self, indices, where):
            rows = np.asarray(indices)
            x = np.concatenate([np.asarray(self.visits.arrays[self.visit, v][rows], np.float32) for v in P.VIEWS])
            return torch.from_numpy(x[:, None]).to(where)

    def code(bank):
        return np.stack(warm.features(model, bank, device, pool=pool)["code"]).astype(np.float32)

    codes = {f"code_{s}": code(warm.Bank(a.bank, s, "t1", None, False, real=True)) for s in SPLITS}
    for group in ("far", "near"):
        visits = P.Visits(getattr(a, group), a.bank)
        for v in (0, 1):
            codes[f"code_{group}{v + 1}"] = code(Fixed(visits, v))
    part = out.with_name(out.name + f".{os.getpid()}.part.npz")
    np.savez(part, **codes, meta=json.dumps({"arm": arm, "seed": seed, "step": step, "run": name}), done=np.array(True))
    part.rename(out)
    return f"{out.name} {time.time() - t0:.0f} s"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    for name in ("runs", "bank", "far", "near"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    todo = jobs()
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, line in enumerate(pool.map(one, [(a, j) for j in todo]), 1):
            print(f"{k}/{len(todo)} {line} ({time.time() - t0:.0f} s so far)", flush=True)
    missing = [str(j) for j in todo if not good(file_of(a.out, *j))]
    if missing:
        raise SystemExit(f"REFUSED: {len(missing)} files are missing or damaged: {missing[:3]}")
    print(f"CODES {len(todo)} checkpoints in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
