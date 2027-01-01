"""Stage 397: a made-up ADNI folder with the real files' names, columns and shapes, so that pair397.py's loader and the job script run once before the only job.   python fake_adni.py ADNI"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

A, H, rng = Path(sys.argv[1]), Path(__file__).resolve().parent, np.random.default_rng(1)
for d in ("bank_n4_96", "bank_n4_64", "stage105", "stage138", "stage112b", "stage319/visits", "logs"):
    (A / d).mkdir(parents=True, exist_ok=True)
ids = np.array([f"madeup{i:05d}" for i in rng.permutation(1552)])
split = {"train": ids[:1121], "val": ids[1121:1396], "test": ids[1396:]}
read = set(ids[rng.choice(1121, 710, replace=False)]) | set(ids[1121 + rng.choice(431, 272, replace=False)])
geo = np.load(H / "maps330.npz")["GEO16"] >= 0
half = gaussian_filter(rng.normal(size=(96, 96, 96)), 4)
mean = half + np.roll(np.flip(half, 0), 1, 0)
mean = (mean / mean.std() * geo).astype(np.float32)
pattern = np.stack([gaussian_filter(rng.normal(size=(96, 96, 96)), 2) for _ in range(12)]).astype(np.float32)
pattern /= pattern.std((1, 2, 3), keepdims=True)
z = rng.normal(size=(1552, 12)).astype(np.float32)


def scans(rows, out):
    f = np.lib.format.open_memmap(out, "w+", np.float16, (len(rows), 96, 96, 96))
    for i, r in enumerate(rows):
        f[i] = (mean + np.tensordot(0.3 * z[r], pattern, 1) + 0.3 * rng.standard_normal((96, 96, 96), dtype=np.float32)) * geo


at = {s: i for i, s in enumerate(ids)}
for k, v in split.items():
    np.save(A / f"bank_n4_96/{k}_ids.npy", v)
    for view in ("t1", "flair"):
        scans([at[s] for s in v], A / f"bank_n4_96/{k}_{view}.npy")
two = ids[np.concatenate([rng.choice(1121, 298, replace=False), 1121 + np.arange(134)])]
for i in (1, 2):
    for view in ("t1", "flair"):
        scans([at[s] for s in two], A / f"stage319/visits/visit{i}_{view}.npy")
np.save(A / "stage319/visits/keep.npy", rng.random(432) > 0.11)


def table(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


table(A / "stage319/visits/people.csv", [{"subject": s, "gap_years": 3} for s in two])
codes = [x["name"] for x in json.loads((H / "measures371.json").read_text())["measures"]] + ["ST10CV"]
names = "icv brain ventricle hippocampus thickness wmh asymmetry".split()
table(A / "stage105/anchors.csv", [{"subject": s, "t1_file": s + "_t1.nii.gz", "t1_date": "2015-05-05", "flair_file": s + "_fl.nii.gz", "pair_gap_days": 0, "fs_imageuid": i + 1 if s in read else "", **{n: 1.5 for n in names}} for i, s in enumerate(ids)])
table(A / "bank_n4_64/manifest.csv", [{"subject": s, "excluded": 0, "t1_file": s + "_t1_brain_stripped.nii.gz", "flair_file": s + "_fl_brain_stripped.nii.gz"} for s in ids])
table(A / "stage112b/demographics.csv", [{"PTID": s, "PTGENDER": 1 + i % 2, "PTDOB": f"{1 + i % 12}/{1930 + i % 30}"} for i, s in enumerate(ids[5:])])
mix = rng.normal(size=(12, len(codes)))
table(A / "stage138/freesurfer.csv", [{"PTID": s, "IMAGEUID": i + 1, "FSVER": "7.1", "RUNDATE": "2020-01-01", "OVERALLQC": "Pass", **dict(zip(codes, np.round(3000 * np.exp(0.1 * (z[i] @ mix / 3 + rng.normal(size=len(codes)))), 3)))} for i, s in enumerate(ids)])
print("made")
