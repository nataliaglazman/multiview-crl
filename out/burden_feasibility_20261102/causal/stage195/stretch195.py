"""Stage 195's stretch maps (rules in causal/stage195/NOTES.md, written 13 Dec 00:11 before any code or result).

Each T1 scan (t1_04) of a stage 194 bank, plus 1 inside the brain (0 outside) and blurred with sigma 1 voxel
(amendment A1, 13 Dec 00:19), is registered to one template with NiftyReg's reg_aladin and then reg_f3d started from
its affine (amendment A2, 00:40; both with their defaults, one thread each), and the log of the full transformation's
Jacobian determinant on the template's grid (reg_jacobian -jac; determinants below .05 set to .05) is stored. The
template: the mean of the first 200 S0 training scans' registration images, then two rounds of registering those scans
to it and averaging the warped images.

    python stretch195.py template BANK_S0 OUT_DIR [--workers 16]
    python stretch195.py register BANK TEMPLATE_DIR OUT_DIR [--workers 16] [--sizes TRAIN TEST]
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
VIEW = "t1_04"
BLUR = 1.0
FLOOR = 0.05  # amendment A2: a Jacobian determinant below this (a fold) is set to it before the log
_WORK = {}


def prepare(x):
    """The scan's values plus 1 inside the brain (nonzero voxels), 0 outside."""
    x = np.asarray(x, np.float32)
    return np.where(x != 0, x + 1.0, 0.0).astype(np.float32)


def registration_image(x):
    """The image registered (amendment A1): prepare(x) blurred with sigma BLUR voxels, standing in for the scanner's
    point-spread function, which the phantom lacks."""
    from scipy import ndimage

    return ndimage.gaussian_filter(prepare(x), BLUR).astype(np.float32)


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
    _WORK["tmp"] = tempfile.mkdtemp(prefix="reg195_", dir=root)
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
    """One scan (as stored in the bank): its registration image's warp, as register_image."""
    return register_image(registration_image(x))


def register_image(image):
    """One image already prepared for registration (amendment A2: reg_aladin's affine, then reg_f3d from it): its
    warped image; its log Jacobian map (the full transformation's determinant, floored at FLOOR); and its correlation
    with the template (inside the template's brain) before and after the warp, with the number of brain voxels
    floored."""
    tmp = Path(_WORK["tmp"])
    flo, aff, ares, cpp, res, jac = (tmp / f for f in ("flo.nii", "aff.txt", "ares.nii", "cpp.nii", "res.nii",
                                                      "jac.nii"))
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


def run_pool(template_path, mask, root, images, workers, fn=register_one):
    with ProcessPoolExecutor(workers, initializer=_init,
                             initargs=(template_path, mask, str(root), os.sched_getaffinity(0))) as pool:
        yield from pool.map(fn, images, chunksize=4)


def build_template(bank_s0, out, workers=16):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scans = np.load(Path(bank_s0) / f"train_{VIEW}.npy", mmap_mode="r")[:TEMPLATE_N]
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
    meta = {"stage": 195, "bank": str(bank_s0), "n": TEMPLATE_N, "rounds": ROUNDS, "history": history}
    (out / "template.json").write_text(json.dumps(meta, indent=1) + "\n")
    for d in out.glob("reg195_*"):
        shutil.rmtree(d, ignore_errors=True)
    return meta


def register_bank(bank, template_dir, out, workers=16, sizes=None):
    bank, template_dir, out = Path(bank), Path(template_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mask = np.load(template_dir / "template_mask.npy")
    summary = {"stage": 195, "bank": str(bank), "template": str(template_dir / "template.nii")}
    for split in ("train", "test"):
        scans = np.load(bank / f"{split}_{VIEW}.npy", mmap_mode="r")
        n = len(scans) if sizes is None else min(len(scans), sizes[split])
        maps = np.lib.format.open_memmap(out / f"{split}_jac.npy", mode="w+", dtype=np.float16,
                                         shape=(n,) + scans.shape[1:])
        quality = np.zeros((n, 3), np.float32)
        for i, (_, logjac, q) in enumerate(run_pool(template_dir / "template.nii", mask, out,
                                                    (scans[j] for j in range(n)), workers)):
            maps[i] = logjac.astype(np.float16)
            quality[i] = q
            if (i + 1) % 500 == 0:
                print(f"{bank.name} {split}: {i + 1} of {n}", flush=True)
        maps.flush()
        np.save(out / f"{split}_quality.npy", quality)
        summary[split] = {"n": n, "corr_before": float(np.median(quality[:, 0])),
                          "corr_after": float(np.median(quality[:, 1])), "floored_voxels": int(quality[:, 2].sum()),
                          "brain_voxels": int(mask.sum()) * n, "corr_after_min": float(quality[:, 1].min())}
    shutil.copy(bank / "test_zc.npy", out / "test_zc.npy")
    shutil.copy(bank / "bank194.json", out / "bank194.json")
    (out / "stretch195.json").write_text(json.dumps(summary, indent=1) + "\n")
    for d in out.glob("reg195_*"):
        shutil.rmtree(d, ignore_errors=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("bank_s0")
    t.add_argument("out")
    t.add_argument("--workers", type=int, default=16)
    r = sub.add_parser("register")
    r.add_argument("bank")
    r.add_argument("template_dir")
    r.add_argument("out")
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--sizes", type=int, nargs=2, metavar=("TRAIN", "TEST"))
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.cmd == "template":
        print(json.dumps(build_template(a.bank_s0, a.out, a.workers)), flush=True)
    else:
        sizes = None if a.sizes is None else {"train": a.sizes[0], "test": a.sizes[1]}
        print(json.dumps(register_bank(a.bank, a.template_dir, a.out, a.workers, sizes)), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
