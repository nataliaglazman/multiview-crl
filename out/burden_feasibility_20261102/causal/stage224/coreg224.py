"""Stage 224 (rules in causal/stage224/NOTES.md, written 15 Dec 22:35 before the run): each subject's FLAIR registered
rigidly to its own T1 and resampled onto the T1's grid.

Inputs are the files the bank reads (ROOT/<subject>/{t1,t2}/: one brain-stripped scan and one brain mask per view).
The fit is align_check.py's: rigid, Mattes mutual information inside the T1 brain mask, three resolutions, from
identity; a second fit starts 4 mm off. The FLAIR and its mask are resampled onto the T1's grid, brain values averaged
from brain voxels only (image / mask, both resampled linearly; new mask = resampled mask >= .5). A subject's correction
is applied only when the fit raises the mutual information, the two starts agree within 0.5 mm, the transform is
plausible (largest displacement under 15 mm, rotations under 5 degrees) and the written FLAIR, read back and fitted
again, is off by under 0.3 mm; otherwise its original FLAIR is linked unchanged and the reason recorded.

Writes OUT/<subject>/t2/ (the corrected FLAIR and mask under their original names, flair_to_t1.tfm), OUT/<subject>/t1/
(links to the original T1 files) and OUT/qc.csv (per subject; stays outside the repo). --summary writes the aggregates
only (no subject IDs).

    python coreg224.py run OUT --summary SUMMARY.json [--workers 12] [--limit N]
    python coreg224.py self-test OUT     (identity reproduces the inputs; a FLAIR moved by a known transform is corrected back)
"""

import argparse
import csv
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = "/data/natalia/ADNI_stripped_masks"
POINTS = {  # MNI mm, RAS (align_check.py)
    "DGM": [(-11, -18, 7), (11, -18, 7), (-25, 2, 0), (25, 2, 0), (-13, 12, 9), (13, 12, 9), (-20, -4, 0), (20, -4, 0)],
    "MTL": [(-27, -22, -14), (27, -22, -14)],
    "VENT": [(-16, -10, 24), (16, -10, 24)],
    "box214": [(-21.4, -15.9, -19.6)],
    "box121": [(23.2, 0.6, 6.7)],
    "box028": [(-20.1, -0.2, 0.2)],
}
REPEAT_MM, MAX_MM, ANGLE_DEG, RESIDUAL_MM = 0.5, 15.0, 5.0, 0.3
OFFSET_START = (4.0, -4.0, 4.0)
BRAIN_SAMPLE = 4000


def subject_files(root, s):
    """(t1, t1 mask, flair, flair mask) when the subject has exactly one of each, else None."""
    def one(view, pattern):
        f = glob.glob(os.path.join(root, s, view, pattern))
        return f[0] if len(f) == 1 else None
    t1 = [f for f in glob.glob(os.path.join(root, s, "t1", "*.nii.gz")) if "_brain_mask" not in f]
    fl = [f for f in glob.glob(os.path.join(root, s, "t2", "*.nii.gz")) if "_brain_mask" not in f and "FLAIR" in f]
    t1m, flm = one("t1", "*_brain_mask*.nii.gz"), one("t2", "*FLAIR*_brain_mask*.nii.gz")
    if len(t1) == 1 and len(fl) == 1 and t1m and flm:
        return t1[0], t1m, fl[0], flm
    return None


def subjects(root):
    return [s for s in sorted(os.listdir(root)) if subject_files(root, s)]


def lps(p):
    return (-float(p[0]), -float(p[1]), float(p[2]))


def register(sitk, fixed, moving, mask, centre, start, seed):
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(50)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.05, seed)
    r.SetMetricFixedMask(mask)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 300, relaxationFactor=0.5)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4, 2, 1])
    r.SetSmoothingSigmasPerLevel([2, 1, 0])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    tx = sitk.Euler3DTransform()
    tx.SetCenter(centre)
    tx.SetTranslation(start)
    r.SetInitialTransform(tx, inPlace=False)
    return as_euler(sitk, r.Execute(fixed, moving))


def as_euler(sitk, tx):
    """The fitted transform as one Euler3DTransform (the registration returns it wrapped)."""
    if tx.GetName() == "CompositeTransform":
        tx = sitk.CompositeTransform(tx).GetNthTransform(0)
    return sitk.Euler3DTransform(tx)


def mutual_information(sitk, fixed, moving, mask, tx):
    """Mattes mutual information on every brain voxel (SimpleITK returns it negated: lower is better)."""
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(50)
    r.SetMetricSamplingStrategy(r.NONE)
    r.SetMetricFixedMask(mask)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetInitialTransform(tx)
    return r.MetricEvaluate(fixed, moving)


def displacements(tx, phys):
    return np.array([np.linalg.norm(np.subtract(tx.TransformPoint(p), p)) for p in phys])


def between(ta, tb, phys):
    return np.array([np.linalg.norm(np.subtract(ta.TransformPoint(p), tb.TransformPoint(p))) for p in phys])


def resample(sitk, fixed, image, mask, tx):
    """The image and mask moved onto `fixed`'s grid by `tx`; brain values averaged from brain voxels only. Arrays in
    nibabel's (i, j, k) order: float32 image, uint8 mask."""
    img = sitk.GetArrayFromImage(sitk.Resample(image, fixed, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    msk = sitk.GetArrayFromImage(sitk.Resample(sitk.Cast(mask, sitk.sitkFloat32), fixed, tx, sitk.sitkLinear, 0.0,
                                               sitk.sitkFloat32))
    keep = msk >= 0.5
    out = np.zeros_like(img)
    out[keep] = img[keep] / msk[keep]
    return out.transpose(2, 1, 0).astype(np.float32), keep.transpose(2, 1, 0).astype(np.uint8)


def write_like(nib, template_path, data, path):
    """`data` written with `template_path`'s header and affine (same grid, same dtype)."""
    t = nib.load(template_path)
    hdr = t.header.copy()
    hdr.set_data_dtype(t.get_data_dtype())
    img = nib.Nifti1Image(data.astype(t.get_data_dtype()), t.affine, header=hdr)
    img.set_sform(t.get_sform(), code=int(t.header["sform_code"]))
    img.set_qform(t.get_qform(), code=int(t.header["qform_code"]))
    tmp = path + ".part.nii.gz"
    nib.save(img, tmp)
    os.replace(tmp, path)


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def correct(job):
    """One subject: fit, check, resample, write, read back and check again. Returns the qc row."""
    s, root, out = job
    import nibabel as nib
    import SimpleITK as sitk

    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    t1f, t1mf, flf, flmf = subject_files(root, s)
    fixed = sitk.ReadImage(t1f, sitk.sitkFloat32)
    moving = sitk.ReadImage(flf, sitk.sitkFloat32)
    mask = sitk.ReadImage(t1mf, sitk.sitkUInt8) > 0
    fmask = sitk.ReadImage(flmf, sitk.sitkUInt8) > 0
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(mask, sitk.sitkUInt8))
    centre = stats.GetCentroid(1)
    a = sitk.GetArrayFromImage(mask).astype(bool)
    b = sitk.GetArrayFromImage(fmask).astype(bool)
    dice_before = 2 * (a & b).sum() / (a.sum() + b.sum())
    rng = np.random.default_rng(0)
    vox = np.argwhere(a)[rng.choice(int(a.sum()), BRAIN_SAMPLE, replace=False)][:, ::-1]
    brain = [fixed.TransformIndexToPhysicalPoint([int(v) for v in p]) for p in vox]

    t0 = time.time()
    fit = register(sitk, fixed, moving, mask, centre, (0.0, 0.0, 0.0), 1)
    fit2 = register(sitk, fixed, moving, mask, centre, OFFSET_START, 2)
    identity = sitk.Euler3DTransform()
    identity.SetCenter(centre)
    mi_before = mutual_information(sitk, fixed, moving, mask, identity)
    mi_after = mutual_information(sitk, fixed, moving, mask, fit)
    d_brain = displacements(fit, brain)
    row = {"subject": s, "mi_before": mi_before, "mi_after": mi_after, "dice_before": dice_before,
           "brain_mean": d_brain.mean(), "brain_max": d_brain.max(),
           "repeat": between(fit, fit2, brain).mean(),
           "angle_max_deg": float(np.degrees(np.max(np.abs([fit.GetAngleX(), fit.GetAngleY(), fit.GetAngleZ()])))),
           "tx": fit.GetTranslation()[0], "ty": fit.GetTranslation()[1], "tz": fit.GetTranslation()[2]}
    for name, pts in POINTS.items():
        row[name] = displacements(fit, [lps(p) for p in pts]).mean()
    reasons = []
    if not mi_after < mi_before:
        reasons.append("mutual information not raised")
    if row["repeat"] >= REPEAT_MM:
        reasons.append("starts disagree")
    if row["brain_max"] >= MAX_MM or row["angle_max_deg"] >= ANGLE_DEG:
        reasons.append("implausible transform")

    os.makedirs(os.path.join(out, s, "t1"), exist_ok=True)
    os.makedirs(os.path.join(out, s, "t2"), exist_ok=True)
    for f in (t1f, t1mf):
        link(f, os.path.join(out, s, "t1", os.path.basename(f)))
    fl_out = os.path.join(out, s, "t2", os.path.basename(flf))
    flm_out = os.path.join(out, s, "t2", os.path.basename(flmf))
    row.update(residual_brain=np.nan, residual_DGM=np.nan, dice_after=dice_before)
    if not reasons:
        img, msk = resample(sitk, fixed, moving, fmask, fit)
        for p in (fl_out, flm_out):
            if os.path.lexists(p):
                os.remove(p)
        write_like(nib, flf, img, fl_out)
        write_like(nib, flmf, msk, flm_out)
        sitk.WriteTransform(fit, os.path.join(out, s, "t2", "flair_to_t1.tfm"))
        back = sitk.ReadImage(fl_out, sitk.sitkFloat32)
        res = register(sitk, fixed, back, mask, centre, (0.0, 0.0, 0.0), 5)
        row["residual_brain"] = displacements(res, brain).mean()
        row["residual_DGM"] = displacements(res, [lps(p) for p in POINTS["DGM"]]).mean()
        c = sitk.GetArrayFromImage(sitk.ReadImage(flm_out, sitk.sitkUInt8)).astype(bool)
        row["dice_after"] = 2 * (a & c).sum() / (a.sum() + c.sum())
        if row["residual_brain"] >= RESIDUAL_MM:
            reasons.append("residual after correction")
    if reasons:
        for p in (fl_out, flm_out, os.path.join(out, s, "t2", "flair_to_t1.tfm")):
            if os.path.lexists(p):
                os.remove(p)
        link(flf, fl_out)
        link(flmf, flm_out)
        row["dice_after"] = dice_before
    row["applied"] = int(not reasons)
    row["reason"] = "; ".join(reasons)
    row["seconds"] = time.time() - t0
    return row


def q(x, p):
    x = np.asarray([v for v in x if np.isfinite(v)])
    return float(np.quantile(x, p)) if len(x) else float("nan")


def summary(rows):
    ap = [r for r in rows if r["applied"]]
    out = {"subjects": len(rows), "applied": len(ap), "applied_share": len(ap) / max(len(rows), 1),
           "flagged": {}, "before": {}, "after": {}}
    for r in rows:
        for why in filter(None, r["reason"].split("; ")):
            out["flagged"][why] = out["flagged"].get(why, 0) + 1
    for name in list(POINTS) + ["brain_mean"]:
        x = [r[name] for r in rows]
        out["before"][name] = {"median": q(x, .5), "p75": q(x, .75), "p90": q(x, .9),
                               "share_ge_2mm": float(np.mean(np.asarray(x) >= 2)),
                               "share_ge_4mm": float(np.mean(np.asarray(x) >= 4))}
    out["before"]["repeat_median"] = q([r["repeat"] for r in rows], .5)
    out["before"]["repeat_max"] = float(max(r["repeat"] for r in rows))
    out["before"]["angle_max_deg_median"] = q([r["angle_max_deg"] for r in rows], .5)
    out["before"]["translation_mean_lps"] = [float(np.mean([r[k] for r in rows])) for k in ("tx", "ty", "tz")]
    out["before"]["translation_sd_lps"] = [float(np.std([r[k] for r in rows])) for k in ("tx", "ty", "tz")]
    out["after"]["residual_DGM"] = {"median": q([r["residual_DGM"] for r in ap], .5),
                                    "p90": q([r["residual_DGM"] for r in ap], .9)}
    out["after"]["residual_brain"] = {"median": q([r["residual_brain"] for r in ap], .5),
                                      "p90": q([r["residual_brain"] for r in ap], .9)}
    out["dice"] = {"before_median": q([r["dice_before"] for r in rows], .5),
                   "after_median": q([r["dice_after"] for r in rows], .5),
                   "before_p10": q([r["dice_before"] for r in rows], .1),
                   "after_p10": q([r["dice_after"] for r in rows], .1)}
    out["pass"] = {"applied_at_least_98pct": out["applied_share"] >= 0.98,
                   "residual_DGM_median_under_0.1mm": out["after"]["residual_DGM"]["median"] < 0.1,
                   "dice_median_rises": out["dice"]["after_median"] > out["dice"]["before_median"]}
    out["verdict"] = "passes" if all(out["pass"].values()) else "fails"
    return out


def run(a):
    os.makedirs(a.out, exist_ok=True)
    subs = subjects(ROOT)
    if a.limit:
        subs = [subs[i] for i in np.random.default_rng(224).choice(len(subs), a.limit, replace=False)]
    print(f"{time.strftime('%H:%M')} {len(subs)} subjects, {a.workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(correct, [(s, ROOT, a.out) for s in subs], chunksize=1)):
            rows.append(r)
            if (i + 1) % 100 == 0:
                print(f"{time.strftime('%H:%M')} {i + 1} done; applied so far {sum(x['applied'] for x in rows)}",
                      flush=True)
    keys = list(rows[0])
    tmp = os.path.join(a.out, "qc.csv.part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, os.path.join(a.out, "qc.csv"))
    out = summary(rows)
    out["written"] = time.strftime("%Y-%m-%d %H:%M")
    text = json.dumps(out, indent=1)
    assert "_S_" not in text
    with open(a.summary, "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"{time.strftime('%H:%M')} STAGE 224 {out['verdict'].upper()}")


def self_test(a):
    """Identity reproduces the inputs exactly; a FLAIR moved by a known rigid transform is corrected back onto the
    same place as the unmoved FLAIR's correction; the written files keep their headers."""
    import nibabel as nib
    import SimpleITK as sitk

    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(4)
    os.makedirs(a.out, exist_ok=True)
    s = subjects(ROOT)[int(np.random.default_rng(1).integers(0, 1776))]
    t1f, t1mf, flf, flmf = subject_files(ROOT, s)
    fixed = sitk.ReadImage(t1f, sitk.sitkFloat32)
    moving = sitk.ReadImage(flf, sitk.sitkFloat32)
    fmask = sitk.ReadImage(flmf, sitk.sitkUInt8) > 0
    ident = sitk.Euler3DTransform()
    img, msk = resample(sitk, fixed, moving, fmask, ident)
    orig = np.asarray(nib.load(flf).dataobj, np.float32)
    origm = np.asarray(nib.load(flmf).dataobj)
    assert np.array_equal(msk, (origm > 0).astype(np.uint8)), "identity changed the mask"
    assert np.abs(img - orig * (origm > 0)).max() < 1e-6, "identity changed the image"  # interpolation round-off only
    p = os.path.join(a.out, "identity.nii.gz")
    write_like(nib, flf, img, p)
    w, o = nib.load(p), nib.load(flf)
    assert np.array_equal(w.affine, o.affine) and w.get_data_dtype() == o.get_data_dtype()
    assert np.abs(np.asarray(w.dataobj) - np.asarray(o.dataobj)).max() < 1e-6, "identity file differs from the input"
    print("identity: mask, affine and dtype reproduced exactly; image within 1e-6 (interpolation round-off)")
    # move the FLAIR by a known rigid transform; its correction must land where the unmoved FLAIR's correction lands
    known = sitk.Euler3DTransform()
    known.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint([90, 108, 90]))
    known.SetRotation(np.radians(2.0), np.radians(-1.5), np.radians(1.0))
    known.SetTranslation((2.5, -3.0, 1.5))
    moved = sitk.Resample(moving, moving, known, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    movedm = sitk.Resample(fmask, fmask, known, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8) > 0
    mask = sitk.ReadImage(t1mf, sitk.sitkUInt8) > 0
    st = sitk.LabelShapeStatisticsImageFilter()
    st.Execute(sitk.Cast(mask, sitk.sitkUInt8))
    centre = st.GetCentroid(1)
    fit0 = register(sitk, fixed, moving, mask, centre, (0.0, 0.0, 0.0), 1)
    fit1 = register(sitk, fixed, moved, mask, centre, (0.0, 0.0, 0.0), 1)
    img0, _ = resample(sitk, fixed, moving, fmask, fit0)
    img1, _ = resample(sitk, fixed, moved, movedm, fit1)
    a_ = np.asarray(sitk.GetArrayFromImage(mask)).transpose(2, 1, 0).astype(bool)
    r = np.corrcoef(img0[a_], img1[a_])[0, 1]
    rng = np.random.default_rng(0)
    pts = [fixed.TransformIndexToPhysicalPoint([int(v) for v in p])
           for p in np.argwhere(a_)[rng.choice(int(a_.sum()), 2000, replace=False)]]
    # the moved FLAIR's correction must equal the known move composed with the unmoved FLAIR's correction
    gap = np.array([np.linalg.norm(np.subtract(fit1.TransformPoint(p),
                                               known.GetInverse().TransformPoint(fit0.TransformPoint(p))))
                    for p in pts])
    print(f"known move (2.5, -3.0, 1.5) mm and (2.0, -1.5, 1.0) deg: corrections agree within {gap.mean():.3f} mm "
          f"(mean over the brain); corrected images correlate {r:.4f}")
    assert gap.mean() < 0.3 and r > 0.98, (gap.mean(), r)
    os.remove(p)
    print("SELF-TEST PASSES")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "self-test"))
    p.add_argument("out")
    p.add_argument("--summary")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    if a.cmd == "run":
        if not a.summary:
            p.error("run needs --summary")
        run(a)
    else:
        self_test(a)


if __name__ == "__main__":
    main()
