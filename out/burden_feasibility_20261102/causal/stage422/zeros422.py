"""Whose are the zeros inside the FLAIR's brain mask, and does cut422.py put them on the same tissue? The people with the largest offsets that are done. Group medians only."""
import csv, os, sys
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
import place422 as P
C = P.C
rows = [r for r in csv.DictReader(open(f"{P.ALIGNED}/qc.csv")) if r["applied"] == "1"]
key = sys.argv[2]
rows = sorted(rows, key=lambda r: -float(r[key]))
def one(s):
    import nibabel as nib, SimpleITK as sitk
    t1f, t1m, stripped, flmf = C.subject_files(C.ROOT, s)
    _, _, twice, mask = C.subject_files(P.ALIGNED, s)
    name = os.path.basename(twice); L = lambda f: np.asarray(nib.load(f).dataobj)
    done = f"/data/natalia/ADNI_flair_on_t1_once_cut/{s}/t2/{name}"
    if not os.path.exists(done): return None
    base = os.path.basename(stripped).split("_brain_stripped")[0]
    whole = L(f"{P.DATA}/ADNI_registered/{s}/t2/{base}.nii.gz").astype(float); m0 = L(flmf) > 0; z0 = (L(stripped) == 0) & m0
    m1 = L(mask) > 0; full = L(f"/data/natalia/ADNI_flair_on_t1_once/{s}/t2/{name}").astype(float); z1 = (L(done) == 0) & m1; place = z0 & m1  # place: left at the old common-space places
    t1 = L(t1m) > 0; t1zero = (L(t1f) == 0) & t1
    e = {"FLAIR": edt(m0), "T1": edt(t1)}
    ref = whole[m0].mean(); depth0 = edt(m0)[z0].mean()
    # the moved zeros of the wrong kind and the right kind against the scan's values at the old zeros
    dice = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum())
    return [whole[z0].mean() / ref, full[z1].mean() / ref, full[place].mean() / ref, depth0, edt(m1)[z1].mean(), edt(m1)[place].mean(), dice(z0, t1zero), dice(z1, t1zero), np.std(e["FLAIR"][z0]), np.std(e["T1"][z0 & t1]), z0.sum() / m0.sum()]
from joblib import Parallel, delayed
got = [r for r in Parallel(n_jobs=6)(delayed(one)(r["subject"]) for r in rows[:int(sys.argv[1])]) if r]
r = np.median(np.array(got), 0); print("people", len(got))
for k, x in zip(("FLAIR value at the old zeros (brain mean = 1)", "FLAIR value at the new zeros, moved with the scan", "... if left at the old common-space places", "depth below the FLAIR mask's edge, old zeros, mm", "depth, new zeros moved", "depth, zeros left in place", "overlap of old FLAIR zeros with the T1's zeros", "overlap of new FLAIR zeros with the T1's zeros", "spread of depth below FLAIR's edge", "spread of depth below T1's edge", "share"), r): print(f"{k:55s} {x:.3f}")
