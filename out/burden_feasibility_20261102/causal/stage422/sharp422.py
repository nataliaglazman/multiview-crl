"""Why are the once-placed FLAIRs sharper? On N random people: neighbour differences of raw values (no N4, no scaling), old, new, and the original grid's phases. Group medians only."""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_erosion
import place422 as P
C = P.C
names = [Path(f).parent.name for f in sorted(glob.glob("/data/natalia/ADNI_flair_on_t1_once/*/qc.json"))]
names = [names[i] for i in np.random.default_rng(5).choice(len(names), int(sys.argv[1]), replace=False)]
def edges(x, m):
    out = []
    for ax in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        k = m[tuple(a)] & m[tuple(b)]
        out.append(np.abs(x[tuple(a)] - x[tuple(b)])[k].mean())
    return np.array(out)
def blur(grid, tx, original, m):
    """What linear resampling leaves of white noise's power at the grid's brain voxels (1 none lost, .30 = random phases on three axes)."""
    pts, _ = P.brain_points(sitk, grid, m, 4000)
    ix = np.array([original.TransformPhysicalPointToContinuousIndex(tx.TransformPoint([float(v) for v in q])) for q in pts])
    f = ix - np.floor(ix)
    return ((1 - f)**2 + f**2).mean(0)
rows = []
for s in names:
    q = json.loads(Path(f"/data/natalia/ADNI_flair_on_t1_once/{s}/qc.json").read_text())
    if not q["ok"] or q["source"] != "saved":
        continue
    t1f, _, stripped, flmf = C.subject_files(C.ROOT, s)
    _, _, once, oncem = C.subject_files(P.ALIGNED, s)
    base = os.path.basename(stripped).split("_brain_stripped")[0]
    stored = sitk.ReadImage(f"{P.DATA}/ADNI_registered/{s}/t2/{base}.nii.gz", sitk.sitkFloat32)
    new = sitk.ReadImage(f"/data/natalia/ADNI_flair_on_t1_once/{s}/t2/{os.path.basename(once)}", sitk.sitkFloat32)
    twice = sitk.ReadImage(once, sitk.sitkFloat32)
    m0, m1 = (binary_erosion(sitk.GetArrayFromImage(sitk.ReadImage(f)) > 0, iterations=3) for f in (flmf, oncem))
    centre = np.array(stored.TransformContinuousIndexToPhysicalPoint([90, 108, 90]))
    tx = P.saved_transform(sitk, f"{P.DATA}/ADNI_registered/registration/reg_aladdin/{s}_aff.txt", centre)
    both = sitk.CompositeTransform(3); both.AddTransform(tx); both.AddTransform(C.as_euler(sitk, sitk.ReadTransform(str(Path(once).parent / "flair_to_t1.tfm"))))
    org = sitk.ReadImage(P.originals(s, base)[0], sitk.sitkFloat32)
    a, b, c = (sitk.GetArrayFromImage(x) for x in (stored, new, twice))
    r = tx.GetMatrix(); ang = np.degrees(np.arccos((np.trace(np.array(r).reshape(3, 3)) - 1) / 2))
    rows.append(np.r_[edges(a, m0), edges(b, m1), edges(c, m1), blur(stored, tx, org, m0), blur(sitk.ReadImage(t1f), both, org, m1), a[m0].std(), b[m1].std(), a[m0].mean(), b[m1].mean(), org.GetSpacing(), ang])
r = np.array(rows); med = lambda x: np.round(np.median(x, 0), 3).tolist()
print("people", len(r)); print("new/old edges per array axis", med(r[:, 3:6] / r[:, :3]), "all", med(r[:, 3:6].sum(1) / r[:, :3].sum(1))); print("twice/old", med(r[:, 6:9].sum(1) / r[:, :3].sum(1)))
print("noise power kept per original axis, old", med(r[:, 9:12]), "new", med(r[:, 12:15]), "product", med(r[:, 9:12].prod(1)), med(r[:, 12:15].prod(1)))
print("spread new/old", med(r[:, 16] / r[:, 15]), "mean new/old", med(r[:, 18] / r[:, 17]), "original voxel mm", med(r[:, 19:22]), "turn of the original placement, degrees", med(r[:, 22]))
