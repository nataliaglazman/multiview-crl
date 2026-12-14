"""Stage 197's stretch maps on ADNI (rules in causal/stage197/NOTES.md, written 13 Dec 00:24 before any code or result).

Each T1 scan of the 2 mm bank (bank_n4_96, every split), shifted to at least 1 inside the brain and 0 outside (no blur:
real scans have partial volume), is registered to one template with NiftyReg's reg_aladin and then reg_f3d started
from its affine (amendment A1, 13 Dec 00:40; both with their defaults, one thread each), and the log of the full
transformation's Jacobian determinant on the template's grid (reg_jacobian -jac; below .05 set to .05) is stored in the
bank's layout: {split}_jac.npy (float16) beside a copy of {split}_ids.npy. The template, as stage 195: the mean of the
first 200 training scans' registration images, then two rounds of registering those scans to it and averaging the
warped images.

    python stretch197.py template BANK OUT_DIR [--workers 32]
    python stretch197.py register BANK TEMPLATE_DIR OUT_DIR [--workers 32]
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

TEMPLATE_N, ROUNDS = 200, 2
VIEW = "t1"
SPLITS = ("train", "val", "test")
FLOOR = 0.05  # amendment A1: a Jacobian determinant below this (a fold) is set to it before the log
_WORK = {}


def registration_image(x):
    """Inside the brain (nonzero voxels), the value minus the brain's minimum, plus 1; 0 outside."""
    x = np.asarray(x, np.float32)
    brain = x != 0
    out = np.zeros(x.shape, np.float32)
    if brain.any():
        out[brain] = x[brain] - x[brain].min() + 1.0
    return out


def save(path, x):
    import nibabel as nib

    nib.save(nib.Nifti1Image(np.asarray(x, np.float32), np.eye(4)), str(path))


def load(path):
    import nibabel as nib

    return np.asarray(nib.load(str(path)).get_fdata(), np.float32)


def _init(template_path, mask, root, cpus=None):
    if cpus:  # forked workers can inherit a narrow CPU set here (seen on the PC): use the parent's
        try:
            os.sched_setaffinity(0, cpus)
        except OSError:
            pass
    _WORK["cpus"] = sorted(cpus) if cpus else None
    _WORK["template"] = str(template_path)
    _WORK["mask"] = mask
    _WORK["tmp"] = tempfile.mkdtemp(prefix="reg197_", dir=root)
    _WORK["ref"] = load(template_path)[mask]


def _pin():
    """taskset with the parent's CPU set: worker processes here can end up on two CPUs (seen on the PC, cause
    unknown), and a registration inherits its worker's set. Where it runs does not change its result."""
    if not _WORK.get("cpus") or shutil.which("taskset") is None:
        return []
    return ["taskset", "-c", ",".join(str(c) for c in _WORK["cpus"])]


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def register_one(x):
    """One stored scan (amendment A1: reg_aladin's affine, then reg_f3d from it): its warped registration image; its log
    Jacobian map (the full transformation's determinant, floored at FLOOR); and its correlation with the template
    (inside the template's brain) before and after the warp, with the number of brain voxels floored."""
    tmp = Path(_WORK["tmp"])
    flo, aff, ares, cpp, res, jac = (tmp / f for f in ("flo.nii", "aff.txt", "ares.nii", "cpp.nii", "res.nii",
                                                      "jac.nii"))
    image = registration_image(x)
    save(flo, image)
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE, "check": True}
    pin = _pin()
    subprocess.run(pin + ["reg_aladin", "-ref", _WORK["template"], "-flo", str(flo), "-aff", str(aff), "-res",
                          str(ares), "-omp", "1", "-voff"], **quiet)
    subprocess.run(pin + ["reg_f3d", "-ref", _WORK["template"], "-flo", str(flo), "-aff", str(aff), "-cpp", str(cpp),
                          "-res", str(res), "-omp", "1", "-voff", "-pad", "0"], **quiet)
    subprocess.run(pin + ["reg_jacobian", "-trans", str(cpp), "-ref", _WORK["template"], "-jac", str(jac),
                          "-omp", "1"], **quiet)
    warped, det = load(res), np.nan_to_num(load(jac), nan=FLOOR)
    m = _WORK["mask"]
    floored = int((det[m] < FLOOR).sum())
    logjac = np.log(np.maximum(det, FLOOR)).astype(np.float32)
    return warped, logjac, (_corr(_WORK["ref"], image[m]), _corr(_WORK["ref"], warped[m]), floored)


def run_pool(template_path, mask, root, images, workers):
    with ProcessPoolExecutor(workers, initializer=_init,
                             initargs=(template_path, mask, str(root), os.sched_getaffinity(0))) as pool:
        yield from pool.map(register_one, images, chunksize=2)


def build_template(bank, out, workers=32):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scans = np.load(Path(bank) / f"train_{VIEW}.npy", mmap_mode="r")[:TEMPLATE_N]
    mask = np.mean([np.asarray(s) != 0 for s in scans], 0) >= 0.5
    template = np.mean([registration_image(s) for s in scans], 0)
    history = []
    for r in range(ROUNDS):
        path = out / f"template_round{r}.nii"
        save(path, template)
        warped, quality = [], []
        for w, _, q in run_pool(path, mask, out, list(scans), workers):
            warped.append(w)
            quality.append(q)
        template = np.mean(warped, 0)
        q = np.array(quality)
        history.append({"round": r, "corr_before": float(np.median(q[:, 0])), "corr_after": float(np.median(q[:, 1])),
                        "floored_voxels": int(q[:, 2].sum())})
        print(f"template round {r}: median correlation {history[-1]['corr_before']:.3f} -> "
              f"{history[-1]['corr_after']:.3f}", flush=True)
    save(out / "template.nii", template)
    np.save(out / "template_mask.npy", mask)
    meta = {"stage": 197, "n": len(scans), "rounds": ROUNDS, "history": history}
    (out / "template.json").write_text(json.dumps(meta, indent=1) + "\n")
    for d in out.glob("reg197_*"):
        shutil.rmtree(d, ignore_errors=True)
    return meta


def register_bank(bank, template_dir, out, workers=32):
    bank, template_dir, out = Path(bank), Path(template_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mask = np.load(template_dir / "template_mask.npy")
    summary = {"stage": 197}
    for split in SPLITS:
        scans = np.load(bank / f"{split}_{VIEW}.npy", mmap_mode="r")
        n = len(scans)
        maps = np.lib.format.open_memmap(out / f"{split}_jac.npy", mode="w+", dtype=np.float16,
                                         shape=(n,) + scans.shape[1:])
        quality = np.zeros((n, 3), np.float32)
        for i, (_, logjac, q) in enumerate(run_pool(template_dir / "template.nii", mask, out,
                                                    (scans[j] for j in range(n)), workers)):
            maps[i] = logjac.astype(np.float16)
            quality[i] = q
            if (i + 1) % 250 == 0:
                print(f"{split}: {i + 1} of {n} registered", flush=True)
        maps.flush()
        np.save(out / f"{split}_quality.npy", quality)
        shutil.copy(bank / f"{split}_ids.npy", out / f"{split}_ids.npy")
        summary[split] = {"n": n, "corr_before": float(np.median(quality[:, 0])),
                          "corr_after": float(np.median(quality[:, 1])), "floored_voxels": int(quality[:, 2].sum()),
                          "brain_voxels": int(mask.sum()) * n, "corr_after_min": float(quality[:, 1].min())}
        print(f"{split}: {n} registered; median correlation {summary[split]['corr_before']:.3f} -> "
              f"{summary[split]['corr_after']:.3f}", flush=True)
    (out / "stretch197.json").write_text(json.dumps(summary, indent=1) + "\n")
    for d in out.glob("reg197_*"):
        shutil.rmtree(d, ignore_errors=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("bank")
    t.add_argument("out")
    t.add_argument("--workers", type=int, default=32)
    r = sub.add_parser("register")
    r.add_argument("bank")
    r.add_argument("template_dir")
    r.add_argument("out")
    r.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.cmd == "template":
        build_template(a.bank, a.out, a.workers)
    else:
        register_bank(a.bank, a.template_dir, a.out, a.workers)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
