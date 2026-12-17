"""Stage 224, amendment A1 (causal/stage224/NOTES.md; proposed 16 Dec 00:08, applied 08:27 on the user's "Apply A1").

Refits only the subjects the as-run table (OUT/qc.csv) held back, with coreg224.py's fit, resampling and checks:
  - rule 3 (plausibility) dropped;
  - where the two starts agree (repeat under 0.5 mm), the identity-start fit, as before;
  - where they disagree, nine fits (identity, +-4 mm on each axis, +-3 degrees about the left-right axis; sampling seeds
    1-9); the best-MI fit (every brain voxel) is taken when at least 3 of the 9, itself included, land within 0.5 mm of
    it (mean over the brain);
  - rules 1 (mutual information raised over identity) and 4 (residual under 0.3 mm on the written FLAIR) stay.
The as-run table is kept as OUT/qc_asrun.csv; OUT/qc.csv takes the refitted rows. --summary writes the aggregates over
all subjects under A1 (no subject IDs).

    python coreg224_a1.py run OUT --summary SUMMARY.json [--workers 10]
    python coreg224_a1.py check OUT   (the refit reproduces the as-run fit for 3 held-back subjects; writes nothing)
"""

import argparse
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coreg224 as c  # noqa: E402

AGREE_STARTS = 3
NINE = [((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))] + \
       [(tuple(s * 4.0 * (i == ax) for i in range(3)), (0.0, 0.0, 0.0)) for ax in range(3) for s in (1, -1)] + \
       [((0.0, 0.0, 0.0), (np.radians(s * 3.0), 0.0, 0.0)) for s in (1, -1)]


def register_from(sitk, fixed, moving, mask, centre, start, angles, seed):
    """coreg224.register with a starting rotation as well as a translation."""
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
    tx.SetRotation(*angles)
    tx.SetTranslation(start)
    r.SetInitialTransform(tx, inPlace=False)
    return c.as_euler(sitk, r.Execute(fixed, moving))


def refit(job):
    """One held-back subject under A1. Returns the qc row (coreg224's columns plus A1's)."""
    s, root, out, write = job
    import nibabel as nib
    import SimpleITK as sitk

    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    t1f, t1mf, flf, flmf = c.subject_files(root, s)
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
    vox = np.argwhere(a)[rng.choice(int(a.sum()), c.BRAIN_SAMPLE, replace=False)][:, ::-1]
    brain = [fixed.TransformIndexToPhysicalPoint([int(v) for v in p]) for p in vox]

    t0 = time.time()
    fit = c.register(sitk, fixed, moving, mask, centre, (0.0, 0.0, 0.0), 1)
    fit2 = c.register(sitk, fixed, moving, mask, centre, c.OFFSET_START, 2)
    identity = sitk.Euler3DTransform()
    identity.SetCenter(centre)
    mi_before = c.mutual_information(sitk, fixed, moving, mask, identity)
    repeat = c.between(fit, fit2, brain).mean()
    chosen, agreeing, start = fit, -1, 0
    if repeat >= c.REPEAT_MM:
        fits = [fit] + [register_from(sitk, fixed, moving, mask, centre, t, r, k + 1)
                        for k, (t, r) in enumerate(NINE) if k > 0]
        mis = [c.mutual_information(sitk, fixed, moving, mask, f) for f in fits]
        start = int(np.argmin(mis))
        chosen = fits[start]
        agreeing = int(sum(c.between(chosen, f, brain).mean() < c.REPEAT_MM for f in fits))
    mi_after = c.mutual_information(sitk, fixed, moving, mask, chosen)
    d_brain = c.displacements(chosen, brain)
    row = {"subject": s, "mi_before": mi_before, "mi_after": mi_after, "dice_before": dice_before,
           "brain_mean": d_brain.mean(), "brain_max": d_brain.max(), "repeat": repeat,
           "angle_max_deg": float(np.degrees(np.max(np.abs([chosen.GetAngleX(), chosen.GetAngleY(),
                                                             chosen.GetAngleZ()])))),
           "tx": chosen.GetTranslation()[0], "ty": chosen.GetTranslation()[1], "tz": chosen.GetTranslation()[2]}
    for name, pts in c.POINTS.items():
        row[name] = c.displacements(chosen, [c.lps(p) for p in pts]).mean()
    reasons = []
    if not mi_after < mi_before:
        reasons.append("mutual information not raised")
    if repeat >= c.REPEAT_MM and agreeing < AGREE_STARTS:
        reasons.append("nine starts disagree")
    row.update(residual_brain=np.nan, residual_DGM=np.nan, dice_after=dice_before)
    if not write:
        row.update(applied=int(not reasons), reason="; ".join(reasons), seconds=time.time() - t0,
                   starts_agreeing=agreeing, start_chosen=start, a1=1)
        return row

    fl_out = os.path.join(out, s, "t2", os.path.basename(flf))
    flm_out = os.path.join(out, s, "t2", os.path.basename(flmf))
    tfm = os.path.join(out, s, "t2", "flair_to_t1.tfm")
    if not reasons:
        img, msk = c.resample(sitk, fixed, moving, fmask, chosen)
        for p in (fl_out, flm_out):
            if os.path.lexists(p):
                os.remove(p)
        c.write_like(nib, flf, img, fl_out)
        c.write_like(nib, flmf, msk, flm_out)
        sitk.WriteTransform(chosen, tfm)
        back = sitk.ReadImage(fl_out, sitk.sitkFloat32)
        res = c.register(sitk, fixed, back, mask, centre, (0.0, 0.0, 0.0), 5)
        row["residual_brain"] = c.displacements(res, brain).mean()
        row["residual_DGM"] = c.displacements(res, [c.lps(p) for p in c.POINTS["DGM"]]).mean()
        m = sitk.GetArrayFromImage(sitk.ReadImage(flm_out, sitk.sitkUInt8)).astype(bool)
        row["dice_after"] = 2 * (a & m).sum() / (a.sum() + m.sum())
        if row["residual_brain"] >= c.RESIDUAL_MM:
            reasons.append("residual after correction")
    if reasons:
        for p in (fl_out, flm_out, tfm):
            if os.path.lexists(p):
                os.remove(p)
        c.link(flf, fl_out)
        c.link(flmf, flm_out)
        row["dice_after"] = dice_before
    row.update(applied=int(not reasons), reason="; ".join(reasons), seconds=time.time() - t0,
               starts_agreeing=agreeing, start_chosen=start, a1=1)
    return row


NUMERIC = ["mi_before", "mi_after", "dice_before", "brain_mean", "brain_max", "repeat", "angle_max_deg", "tx", "ty",
           "tz"] + list(c.POINTS) + ["residual_brain", "residual_DGM", "dice_after", "seconds"]


def read_rows(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in NUMERIC:
                r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
            r["applied"] = int(r["applied"])
            rows.append(r)
    return rows


def held_back(out):
    asrun = os.path.join(out, "qc_asrun.csv")
    return read_rows(asrun if os.path.exists(asrun) else os.path.join(out, "qc.csv"))


def run(a):
    if not os.path.exists(os.path.join(a.out, "qc_asrun.csv")):
        shutil.copy2(os.path.join(a.out, "qc.csv"), os.path.join(a.out, "qc_asrun.csv"))
    rows = held_back(a.out)
    todo = [r["subject"] for r in rows if not r["applied"]]
    print(f"{time.strftime('%H:%M')} A1: {len(todo)} held-back subjects of {len(rows)}, {a.workers} workers", flush=True)
    new = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(refit, [(s, c.ROOT, a.out, True) for s in todo], chunksize=1)):
            new[r["subject"]] = r
            if (i + 1) % 10 == 0:
                print(f"{time.strftime('%H:%M')} {i + 1} done; applied so far {sum(x['applied'] for x in new.values())}",
                      flush=True)
    merged = []
    for r in rows:
        if r["subject"] in new:
            merged.append(new[r["subject"]])
        else:
            merged.append(dict(r, starts_agreeing=-1, start_chosen=0, a1=0))
    keys = list(new[todo[0]])
    tmp = os.path.join(a.out, "qc.csv.part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(merged)
    os.replace(tmp, os.path.join(a.out, "qc.csv"))

    out = c.summary(merged)
    held = [new[s] for s in todo]
    ag = [r for r in held if r["repeat"] < c.REPEAT_MM]
    dis = [r for r in held if r["repeat"] >= c.REPEAT_MM]
    out["A1"] = {
        "refitted": len(held), "applied": int(sum(r["applied"] for r in held)),
        "starts_agree": {"n": len(ag), "applied": int(sum(r["applied"] for r in ag))},
        "starts_disagree": {"n": len(dis), "applied": int(sum(r["applied"] for r in dis)),
                            "agreeing_counts": {str(k): int(sum(r["starts_agreeing"] == k for r in dis))
                                                for k in range(1, 10)},
                            "chosen_start_counts": {str(k): int(sum(r["start_chosen"] == k for r in dis))
                                                    for k in range(9)}},
        "applied_angle_max_deg": {"median": c.q([r["angle_max_deg"] for r in held if r["applied"]], .5),
                                  "max": c.q([r["angle_max_deg"] for r in held if r["applied"]], 1.0)},
        "applied_brain_max_mm": {"median": c.q([r["brain_max"] for r in held if r["applied"]], .5),
                                 "max": c.q([r["brain_max"] for r in held if r["applied"]], 1.0)},
        "held_back_dice_ge_0.9": int(sum((not r["applied"]) and r["dice_before"] >= 0.9 for r in held)),
        "repeat_reproduces_asrun_max_abs_mm": float(max(abs(new[s]["repeat"] - r["repeat"])
                                                        for r in rows for s in [r["subject"]] if s in new)),
    }
    out["written"] = time.strftime("%Y-%m-%d %H:%M")
    text = json.dumps(out, indent=1)
    assert "_S_" not in text
    with open(a.summary, "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"{time.strftime('%H:%M')} STAGE 224 UNDER A1 {out['verdict'].upper()}")


def check(a):
    """The refit's identity and offset fits reproduce the as-run table's numbers for three held-back subjects (one of
    each reason group); nothing is written."""
    rows = held_back(a.out)
    pick = []
    for why in ("implausible transform", "starts disagree", "starts disagree; implausible transform"):
        pick.append(next(r for r in rows if r["reason"] == why))
    with ProcessPoolExecutor(3) as ex:
        got = list(ex.map(refit, [(r["subject"], c.ROOT, a.out, False) for r in pick]))
    for r, g in zip(pick, got):
        d = max(abs(r[k] - g[k]) for k in ("mi_before", "repeat"))
        same_fit = r["reason"] == "implausible transform"
        if same_fit:
            d = max(d, abs(r["brain_mean"] - g["brain_mean"]), abs(r["mi_after"] - g["mi_after"]))
        print(f"group '{r['reason']}': as-run repeat {r['repeat']:.3f}, refit {g['repeat']:.3f}; max abs diff {d:.2e};"
              f" A1 would apply: {g['applied']} ({g['reason'] or 'all rules pass'}; starts agreeing {g['starts_agreeing']})")
        assert d < 1e-6, d
    print("CHECK PASSES: the refit reproduces the as-run fits")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "check"))
    p.add_argument("out")
    p.add_argument("--summary")
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args(argv)
    if a.cmd == "run":
        if not a.summary:
            p.error("run needs --summary")
        run(a)
    else:
        check(a)


if __name__ == "__main__":
    main()
