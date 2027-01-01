"""Where the 9.5% comes from: neighbour differences after each step of adni_bank.prepare, old against new, N random people. Group medians only."""
import os, sys, glob, json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion
sys.path[:0] = ["../..", "../../../.."]
import adni_bank as B, build422 as U
import coreg224 as C
names = [Path(f).parent.name for f in sorted(glob.glob("/data/natalia/ADNI_flair_on_t1_once/*/qc.json"))]
names = [names[i] for i in np.random.default_rng(6).choice(len(names), int(sys.argv[1]), replace=False)]
def one(s):
    _, _, stripped, flmf = C.subject_files(C.ROOT, s)
    _, _, once, oncem = C.subject_files("/data/natalia/ADNI_flair_on_t1", s)
    new = f"/data/natalia/ADNI_flair_on_t1_once/{s}/t2/{os.path.basename(once)}"
    if not os.path.exists(new): return None
    got = []
    for img, mask in ((stripped, flmf), (new, oncem)):
        item = {"z_image": img, "mask_z_image": mask}
        v, sp = B.load(img); m = B.brain_mask(item, "flair"); inner = binary_erosion(m, iterations=3)
        z = v / v[m].std(); n = B.n4(v, m, sp); zn = n / n[m].std()
        got.append([U.edges(v, inner), v[m].std(), v[inner].std(), U.edges(z, inner), U.edges(n, inner), n[m].std(), U.edges(zn, inner), m.sum(), (v[m] == 0).mean(), v[m].mean(), n[m].mean()])
    return np.array(got[1]) / np.maximum(got[0], 1e-9)
from joblib import Parallel, delayed
r = np.array([x for x in Parallel(n_jobs=6)(delayed(one)(s) for s in names) if x is not None]); print("people", len(r))
for k, x in zip(("raw edges", "raw spread in mask", "raw spread inside", "edges/spread", "N4 edges", "N4 spread", "N4 edges/spread", "mask size", "zeros in mask", "mean", "N4 mean"), np.median(r, 0)): print(f"{k:20s} new/old {x:.3f}")
