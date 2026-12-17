"""How far apart are each subject's T1 and FLAIR in the bank's MNI grid? Aggregates only; no IDs written.

The stored scans (/data/natalia/ADNI_stripped_masks, the files the bank reads) were each registered rigidly to the MNI
T1 template on their own (reg_aladin, block matching); the FLAIR was never registered to its own T1. Here each sampled
subject's FLAIR is registered rigidly to its T1 with mutual information (SimpleITK, brain-masked), starting from
identity. The fitted transform's displacement is the residual misalignment between the two scans, in mm.

Reported at the deep grey (thalamus, putamen, caudate, pallidum), the hippocampi, the lateral ventricles, the three
anchor boxes' centres (stage 212's GEO256 boxes 214, 121, 028) and over the brain. Repeatability: every subject is
registered a second time from a 4 mm offset start with another sampling seed; the difference is the method's own noise.
Controls: the metric restricted to the brain's interior (T1 mask eroded 6 mm), so the skull-strip edges cannot drive
it; a known 3 mm shift of the FLAIR must be recovered; the brain-mask centroid offset, independent of intensities.

Read before running (15 Dec 22:20): aligned = the median displacement at the deep grey under 1 mm and near the
repeatability noise; misaligned = a median of at least 2 mm (one bank voxel).

    python align_check.py N_SUBJECTS WORKERS
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = "/data/natalia/ADNI_stripped_masks"
POINTS = {  # MNI mm, RAS
    "DGM": [(-11, -18, 7), (11, -18, 7), (-25, 2, 0), (25, 2, 0), (-13, 12, 9), (13, 12, 9), (-20, -4, 0), (20, -4, 0)],
    "MTL": [(-27, -22, -14), (27, -22, -14)],
    "VENT": [(-16, -10, 24), (16, -10, 24)],
}


def anchor_points():
    z = np.load("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage212/run/parcels212.npz")
    lab = z["GEO256"]
    out = {}
    for b in (214, 121, 28):
        idx = np.argwhere(lab == b).mean(0)
        i2 = idx + np.array([-3, 6, -3])  # bank 96^3 index -> 2 mm grid index (adni_bank.centre_box)
        mm = 2 * i2 + 0.5 + np.array([-90, -126, -72])  # 2 mm block centre -> MNI mm (block_mean starts at 0)
        out[f"box{b:03d}"] = [tuple(mm)]
    return out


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
    return r.Execute(fixed, moving)


def one(args):
    t1f, flf, t1m, flm, points = args
    import SimpleITK as sitk

    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    fixed = sitk.ReadImage(t1f, sitk.sitkFloat32)
    moving = sitk.ReadImage(flf, sitk.sitkFloat32)
    mask = sitk.ReadImage(t1m, sitk.sitkUInt8) > 0
    mflair = sitk.ReadImage(flm, sitk.sitkUInt8) > 0
    a, b = sitk.GetArrayFromImage(mask).astype(bool), sitk.GetArrayFromImage(mflair).astype(bool)
    dice = 2 * (a & b).sum() / (a.sum() + b.sum())
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(mask, sitk.sitkUInt8))
    centre = stats.GetCentroid(1)
    t_a = register(sitk, fixed, moving, mask, centre, (0.0, 0.0, 0.0), 1)
    t_b = register(sitk, fixed, moving, mask, centre, (4.0, -4.0, 4.0), 2)
    inner = sitk.BinaryErode(sitk.Cast(mask, sitk.sitkUInt8), [6, 6, 6]) > 0  # interior only: no brain edge
    t_e = register(sitk, fixed, moving, inner, centre, (0.0, 0.0, 0.0), 3)
    shifted = sitk.Resample(moving, moving, sitk.TranslationTransform(3, (3.0, 0.0, 0.0)), sitk.sitkLinear, 0.0)
    t_s = register(sitk, fixed, shifted, mask, centre, (0.0, 0.0, 0.0), 4)
    sf = sitk.LabelShapeStatisticsImageFilter()
    sf.Execute(sitk.Cast(mflair, sitk.sitkUInt8))
    out_centroid = np.subtract(sf.GetCentroid(1), centre)
    rng = np.random.default_rng(0)
    vox = np.argwhere(a)[rng.choice(int(a.sum()), 4000, replace=False)][:, ::-1]  # (x, y, z) indices
    brain = [fixed.TransformIndexToPhysicalPoint([int(v) for v in p]) for p in vox]
    out = {"dice": dice}
    for name, pts in list(points.items()) + [("brain", None)]:
        phys = brain if pts is None else [lps(p) for p in pts]
        da = np.array([np.linalg.norm(np.subtract(t_a.TransformPoint(p), p)) for p in phys])
        db = np.array([np.linalg.norm(np.subtract(t_a.TransformPoint(p), t_b.TransformPoint(p))) for p in phys])
        de = np.array([np.linalg.norm(np.subtract(t_e.TransformPoint(p), p)) for p in phys])
        dae = np.array([np.linalg.norm(np.subtract(t_a.TransformPoint(p), t_e.TransformPoint(p))) for p in phys])
        ds = np.array([abs(np.linalg.norm(np.subtract(t_s.TransformPoint(p), t_a.TransformPoint(p))) - 3.0)
                       for p in phys])
        out[name] = (da.mean(), db.mean(), de.mean(), dae.mean(), ds.mean())
    p0 = lps((0, -18, 7))
    out["vector"] = np.subtract(t_a.TransformPoint(p0), p0)
    out["centroid"] = out_centroid
    return out


def pairs():
    out = []
    for s in sorted(os.listdir(ROOT)):
        t1 = glob.glob(f"{ROOT}/{s}/t1/*_brain_stripped.nii.gz")
        fl = glob.glob(f"{ROOT}/{s}/t2/*_brain_stripped.nii.gz")
        t1m = glob.glob(f"{ROOT}/{s}/t1/*_brain_mask.nii.gz")
        flm = glob.glob(f"{ROOT}/{s}/t2/*_brain_mask.nii.gz")
        if len(t1) == len(fl) == len(t1m) == len(flm) == 1:
            out.append((t1[0], fl[0], t1m[0], flm[0]))
    return out


if __name__ == "__main__":
    n, workers = int(sys.argv[1]), int(sys.argv[2])
    pts = dict(POINTS, **anchor_points())
    print("anchor centres (MNI mm):", {k: tuple(round(x, 1) for x in v[0]) for k, v in pts.items() if k.startswith("box")})
    allp = pairs()
    rng = np.random.default_rng(224)
    pick = [allp[i] for i in rng.choice(len(allp), n, replace=False)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(one, [p + (pts,) for p in pick]))
    print(f"subjects with one T1 and one FLAIR: {len(allp)}; sampled {n}")
    d = np.array([r["dice"] for r in res])
    print(f"mask Dice T1 vs FLAIR: median {np.median(d):.3f}, 10th pct {np.quantile(d, .1):.3f}")
    for name in list(pts) + ["brain"]:
        mean = np.array([r[name][0] for r in res])
        rep, inner, gap, rec = (np.array([r[name][i] for r in res]) for i in (1, 2, 3, 4))
        print(f"{name:7s} misalignment mm: median {np.median(mean):.2f}, 75th {np.quantile(mean, .75):.2f}, "
              f"90th {np.quantile(mean, .9):.2f}; share >= 2 mm {np.mean(mean >= 2):.2f}, >= 4 mm "
              f"{np.mean(mean >= 4):.2f} | repeat {np.median(rep):.2f}; interior-only median {np.median(inner):.2f} "
              f"(differs by {np.median(gap):.2f}); known 3 mm shift recovered within {np.median(rec):.2f}")
    v = np.array([r["vector"] for r in res])
    print("shift at the thalamus midpoint, LPS mm: mean", v.mean(0).round(2), "spread (sd)", v.std(0).round(2))
    c = np.array([r["centroid"] for r in res])
    print("brain-mask centroid offset FLAIR minus T1, LPS mm: mean", c.mean(0).round(2), "sd", c.std(0).round(2),
          "| correlation with the registration's shift per axis:",
          [round(float(np.corrcoef(c[:, i], v[:, i])[0, 1]), 2) for i in range(3)])
