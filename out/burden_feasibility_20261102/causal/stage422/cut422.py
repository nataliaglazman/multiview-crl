"""Stage 422 part A, one more step: the stored FLAIR is 0 in some voxels inside its brain mask (BET had cut them before SynthStrip drew the mask).
The original FLAIR has real values there, so place422.py filled them, and the scaling by the spread inside the mask changed with them. This cuts the same tissue
again: new FLAIR = 0 where the stored FLAIR, moved by stage 224's transform (nearest voxel), is 0. Lining up is then the only change.

    python cut422.py ONCE OUT --workers 6 --summary JSON          (goes on where it stopped)
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import place422 as P

C = P.C


def cut(job):
    once_root, out, s = job
    import nibabel as nib
    import SimpleITK as sitk

    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    _, _, stripped, flmf = C.subject_files(C.ROOT, s)
    t1f, _, twice, mask = C.subject_files(P.ALIGNED, s)
    name = os.path.basename(twice)
    target, record = Path(out) / s / "t2" / name, Path(out) / s / "cut.json"
    if record.exists():
        return json.loads(record.read_text())
    source = Path(once_root) / s / "t2" / name
    if not source.exists():
        return None
    stored = sitk.ReadImage(stripped, sitk.sitkFloat32)
    tx = C.as_euler(sitk, sitk.ReadTransform(str(Path(twice).parent / "flair_to_t1.tfm")))
    there = sitk.Cast(stored != 0, sitk.sitkUInt8)
    grid = sitk.ReadImage(str(source), sitk.sitkFloat32)
    keep = sitk.GetArrayFromImage(sitk.Resample(there, grid, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)).transpose(2, 1, 0) > 0
    x = np.asarray(nib.load(source).dataobj)
    brain, old = np.asarray(nib.load(mask).dataobj) > 0, np.asarray(nib.load(flmf).dataobj) > 0
    new = np.where(keep & brain, x, 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    C.write_like(nib, str(source), new, str(target))
    row = dict(zero_old=float((np.asarray(nib.load(stripped).dataobj)[old] == 0).mean()), zero_filled=float((x[brain] == 0).mean()), zero_new=float((new[brain] == 0).mean()))
    part = record.with_suffix(".part")
    part.write_text(json.dumps(row))
    os.replace(part, record)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("once")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--names")
    a = ap.parse_args()
    names, t0 = Path(a.names).read_text().split() if a.names else P.people(), time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(cut, [(a.once, a.out, s) for s in names]))
    got = [r for r in rows if r]
    q = {k: np.round(np.quantile([r[k] for r in got], [.1, .5, .9]), 4).tolist() for k in got[0]}
    far = np.abs([r["zero_new"] - r["zero_old"] for r in got])
    text = json.dumps(dict(people=len(names), cut=len(got), share_of_the_mask_at_zero=q, largest_change_of_that_share=float(far.max()), minutes=(time.time() - t0) / 60), indent=1)
    assert "_S_" not in text
    Path(a.summary).write_text(text + "\n")
    print(text, "\nCUT422 DONE", flush=True)
