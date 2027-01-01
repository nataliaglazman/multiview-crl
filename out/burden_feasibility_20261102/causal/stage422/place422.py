"""Stage 422 part A (rules: NOTES.md): each original FLAIR placed on its own T1's grid with ONE linear resampling.

    new(x) = original(P(T(x)));  T = stage 224's flair_to_t1.tfm, P = the FLAIR's original placement in the common space.

P is the saved reg_aladin transform where that recreates the stored FLAIR, else a rigid fit of the original FLAIR to the
stored one. Gate P, per person: correlation >= .999 and largest difference <= .10 SD inside the brain mask. Gate S: the new
FLAIR sits within .2 mm (mean over the brain) of stage 224's aligned one. The aligned mask
is stage 224's, unchanged. A person who fails either gets no file here; build422.py then uses stage 224's FLAIR.

    python place422.py run OUT --summary JSON [--workers 3] [--limit N]     (goes on where it stopped)
    python place422.py self-test

Writes OUT/<subject>/t2/<name of stage 224's FLAIR>, OUT/<subject>/qc.json (one person's numbers: stays in OUT, outside the
repo). --summary holds group numbers only.
"""

import argparse
import csv
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage224"))
import coreg224 as C  # noqa: E402

DATA = "/data/natalia"
ALIGNED = f"{DATA}/ADNI_flair_on_t1"
MIN_R, MAX_GAP, MAX_SHIFT = 0.999, 0.10, 0.2


def saved_transform(sitk, path, centre):
    """reg_aladin's matrix (common space -> original scan, mm, RAS) as a rigid transform in SimpleITK's LPS."""
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    m = flip @ np.loadtxt(path) @ flip
    u, _, vt = np.linalg.svd(m[:3, :3])
    r = u @ vt
    tx = sitk.Euler3DTransform()
    tx.SetCenter([float(c) for c in centre])
    tx.SetMatrix(r.ravel().tolist(), 1e-6)
    tx.SetTranslation((m[:3, 3] + r @ centre - centre).tolist())
    return tx


def sampler(sitk, image):
    """Linear values of an image at physical points (n x 3, LPS mm), 0 outside; and its slope there, by half-voxel steps."""
    from scipy.ndimage import map_coordinates

    data = sitk.GetArrayFromImage(image)
    m = np.array(image.GetDirection()).reshape(3, 3) * np.array(image.GetSpacing())
    back, origin = np.linalg.inv(m), np.array(image.GetOrigin())

    def value(p):
        return map_coordinates(data, ((p - origin) @ back.T)[:, ::-1].T, order=1, mode="constant", cval=0.0, prefilter=False)

    def slope(p, h=0.5):
        return np.stack([(value(p + h * e) - value(p - h * e)) / (2 * h) for e in np.eye(3)], 1)
    return value, slope


def refine(sitk, target, points, moving, r, t, steps=30):
    """Gauss-Newton for a rigid move y = R x + t that makes moving(y) = gain * target(x) + offset at the points."""
    value, slope = sampler(sitk, moving)
    c = points.mean(0)
    for _ in range(steps):
        y = points @ r.T + t
        v, g = value(y), slope(y)
        q = np.concatenate([np.cross(y - c, g), g, -target[:, None], np.ones((len(y), 1))], 1)
        d = np.linalg.lstsq(q, -v, rcond=None)[0]
        w, move, angle = d[:3], d[3:6], np.linalg.norm(d[:3])
        k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(angle, 1e-15)
        e = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
        r, t = e @ r, e @ (t - c) + c + move
        if np.linalg.norm(move) < 1e-3 and angle < 1e-5:
            break
    return r, t


def rigid(sitk, r, t):
    tx = sitk.Euler3DTransform()
    u, _, vt = np.linalg.svd(r)
    tx.SetMatrix((u @ vt).ravel().tolist(), 1e-6)
    tx.SetTranslation([float(x) for x in t])
    return tx


def brain_points(sitk, image, inside, n, seed=0):
    """(n physical points at voxel centres inside the mask, the image there)"""
    at = np.argwhere(inside)
    at = at[np.random.default_rng(seed).choice(len(at), min(n, len(at)), replace=False)]
    m = np.array(image.GetDirection()).reshape(3, 3) * np.array(image.GetSpacing())
    return at[:, ::-1] @ m.T + np.array(image.GetOrigin()), sitk.GetArrayViewFromImage(image)[tuple(at.T)].astype(np.float64)


def fit(sitk, stored, original, mask, start):
    """Same scan, so squared differences: a coarse fit, then Gauss-Newton on 60,000 brain voxels."""
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMeanSquares()
    r.SetMetricFixedMask(mask)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.3, 1)
    r.SetOptimizerAsRegularStepGradientDescent(2.0, 0.01, 100, relaxationFactor=0.5, gradientMagnitudeTolerance=1e-10)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4])
    r.SetSmoothingSigmasPerLevel([2])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r.SetInitialTransform(start, inPlace=False)
    tx = C.as_euler(sitk, r.Execute(stored, original))
    m = np.array(tx.GetMatrix()).reshape(3, 3)
    points, target = brain_points(sitk, stored, sitk.GetArrayViewFromImage(mask) > 0, 60_000)
    return rigid(sitk, *refine(sitk, target, points, original, m, np.array(tx.TransformPoint((0.0, 0.0, 0.0)))))


def shift_between(sitk, one, twice, inside):
    """Mean distance (mm) over the brain between where two versions of one FLAIR sit."""
    from scipy.ndimage import binary_erosion

    points, target = brain_points(sitk, twice, binary_erosion(inside, iterations=3), 60_000)
    r, t = refine(sitk, target, points, one, np.eye(3), np.zeros(3))
    return float(np.linalg.norm(points @ r.T + t - points, axis=1).mean())


def compare(sitk, stored, inside, original, tx):
    a = sitk.GetArrayViewFromImage(stored)[inside]
    b = sitk.GetArrayFromImage(sitk.Resample(original, stored, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32))[inside]
    if b.std() == 0:
        return 0.0, float("inf")
    return float(np.corrcoef(a, b)[0, 1]), float(np.abs(a - b).max() / a.std())


def good(q):
    return q[0] >= MIN_R and q[1] <= MAX_GAP


def originals(s, base):
    """The original FLAIR under the stored one's name: the reoriented file, else the converted one it was made from."""
    return (sorted(glob.glob(f"{DATA}/ADNI_nifti_reorient/{s}/t2/{base}.nii*"))
            or sorted(glob.glob(f"{DATA}/ADNI_nifti/{s}/t2/{base.removesuffix('_RAS')}.nii*"))
            or sorted(glob.glob(f"{DATA}/ADNI_nifti_reorient/{s}/t2/*FLAIR*.nii*")))


def place(job):
    s, out = job
    import nibabel as nib
    import SimpleITK as sitk

    folder = Path(out) / s
    record = folder / "qc.json"
    if record.exists():
        return json.loads(record.read_text())
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    t0 = time.time()
    t1f, _, stripped, flmf = C.subject_files(C.ROOT, s)
    _, _, once, oncem = C.subject_files(ALIGNED, s)
    base = os.path.basename(stripped).split("_brain_stripped")[0]
    stored = sitk.ReadImage(f"{DATA}/ADNI_registered/{s}/t2/{base}.nii.gz", sitk.sitkFloat32)
    fmask = sitk.ReadImage(flmf, sitk.sitkUInt8) > 0
    inside = sitk.GetArrayFromImage(fmask).astype(bool)
    centre = np.array(stored.TransformContinuousIndexToPhysicalPoint([90, 108, 90]))
    row = dict(source="none", r=0.0, gap=None, ok=False)
    for path in originals(s, base):
        original = sitk.ReadImage(path, sitk.sitkFloat32)
        start = saved_transform(sitk, f"{DATA}/ADNI_registered/registration/reg_aladdin/{s}_aff.txt", centre)
        source, tx = "saved", start
        q = compare(sitk, stored, inside, original, tx)
        if not good(q):
            source, tx = "fitted", fit(sitk, stored, original, fmask, start)
            q = compare(sitk, stored, inside, original, tx)
        if q[0] > row["r"]:
            row.update(source=source, r=q[0], gap=q[1], ok=good(q))
        if row["ok"]:
            break
    if row["ok"]:
        to_t1 = C.as_euler(sitk, sitk.ReadTransform(str(Path(once).parent / "flair_to_t1.tfm")))
        both = sitk.CompositeTransform(3)  # applied last first: common point -> stage 224's move -> the original scan
        both.AddTransform(tx)
        both.AddTransform(to_t1)
        grid = sitk.ReadImage(t1f, sitk.sitkFloat32)
        image = sitk.Resample(original, grid, both, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        new = sitk.GetArrayFromImage(image).transpose(2, 1, 0)
        keep = np.asarray(nib.load(oncem).dataobj) > 0
        row["shift_from_224"] = shift_between(sitk, image, sitk.ReadImage(once, sitk.sitkFloat32), keep.transpose(2, 1, 0))
        if not (np.isfinite(new[keep]).all() and row["shift_from_224"] <= MAX_SHIFT):
            row["ok"] = False
        else:
            (folder / "t2").mkdir(parents=True, exist_ok=True)
            C.write_like(nib, once, np.where(keep, new, 0), str(folder / "t2" / os.path.basename(once)))
    row["seconds"] = time.time() - t0
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "qc.part"
    tmp.write_text(json.dumps(row))
    os.replace(tmp, record)
    return row


def people():
    with open(f"{ALIGNED}/qc.csv") as f:
        return [r["subject"] for r in csv.DictReader(f) if r["applied"] == "1"]


def summary(rows):
    def q(key, p):
        return float(np.quantile([r[key] for r in rows if r.get(key) is not None and r["ok"]], p))
    shifts = [r["shift_from_224"] for r in rows if "shift_from_224" in r]
    return dict(people=len(rows), placed=sum(r["ok"] for r in rows), saved=sum(r["ok"] and r["source"] == "saved" for r in rows),
                fitted=sum(r["ok"] and r["source"] == "fitted" for r in rows), failed=sum(not r["ok"] for r in rows),
                r_lowest=q("r", 0), gap_median=q("gap", 0.5), gap_largest=q("gap", 1),
                gate_p_failed=sum("shift_from_224" not in r for r in rows), shift_median=float(np.median(shifts)),
                shift_p99=float(np.quantile(shifts, 0.99)), shift_largest=max(shifts), seconds_median=q("seconds", 0.5))


def run(a):
    names = people()
    if a.limit:
        names = [names[i] for i in np.random.default_rng(a.seed).choice(len(names), a.limit, replace=False)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(place, [(s, a.out) for s in names])):
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"{time.strftime('%H:%M')} {i + 1} of {len(names)}, {sum(not x['ok'] for x in rows)} failed", flush=True)
    text = json.dumps(dict(summary(rows), minutes=(time.time() - t0) / 60), indent=1)
    assert "_S_" not in text
    Path(a.summary).write_text(text + "\n")
    print(text, "\nPLACE422 DONE", flush=True)


def self_test():
    """A made-up scan: the two moves joined into one resampling must land where the exact values are, and be nearer to
    them than two resamplings."""
    import SimpleITK as sitk

    n = 60
    g = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float64)] * 3, indexing="ij"), -1)

    def scene(p):
        return np.sin(p[..., 0] / 2.1) + np.cos(p[..., 1] / 1.9) + np.sin(p[..., 2] / 2.3)

    original = sitk.GetImageFromArray(scene(g[..., ::-1]).astype(np.float32))
    moves = []
    for angle, shift in (((0.05, -0.03, 0.04), (1.3, -0.7, 0.4)), ((-0.02, 0.03, 0.01), (0.6, 0.9, -1.1))):
        tx = sitk.Euler3DTransform()
        tx.SetCenter((30, 30, 30))
        tx.SetRotation(*angle)
        tx.SetTranslation(shift)
        moves.append(tx)
    p, t = moves
    both = sitk.CompositeTransform(3)
    both.AddTransform(p)
    both.AddTransform(t)
    point = (20.0, 25.0, 31.0)
    assert np.allclose(both.TransformPoint(point), p.TransformPoint(t.TransformPoint(point))), "the two moves are joined in the wrong order"
    cut = (slice(10, 50),) * 3
    where = np.array([both.TransformPoint([float(x) for x in q]) for q in g[..., ::-1][cut].reshape(-1, 3)])
    exact = scene(where).reshape(40, 40, 40)
    one = sitk.GetArrayFromImage(sitk.Resample(original, original, both, sitk.sitkLinear))[cut]
    two = sitk.GetArrayFromImage(sitk.Resample(sitk.Resample(original, original, p, sitk.sitkLinear), original, t, sitk.sitkLinear))[cut]
    e1, e2 = np.abs(one - exact).mean(), np.abs(two - exact).mean()
    print(f"mean error: one resampling {e1:.4f}, two {e2:.4f}")
    assert e1 < 0.8 * e2
    inside = np.zeros((n,) * 3, bool)
    inside[cut] = True
    moved = sitk.Resample(original, original, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    points, target = brain_points(sitk, moved, inside, 30_000)
    r, move = refine(sitk, target, points, original, np.eye(3), np.zeros(3))
    true = np.array([t.TransformPoint(q.tolist()) for q in points[:500]])
    off = np.linalg.norm(points[:500] @ r.T + move - true, axis=1).max()
    print(f"a known move found again within {off:.4f} mm; shift_between of a scan and itself {shift_between(sitk, original, original, inside):.1e}")
    assert off < 0.02
    print("SELF-TEST PASSES")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "self-test"))
    ap.add_argument("out", nargs="?")
    ap.add_argument("--summary")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=422)
    args = ap.parse_args()
    self_test() if args.cmd == "self-test" else run(args)
