"""Stage 410's rehearsal folder: made-up people in the cluster's file layout. No real scan, person or measure.
  python world410.py CHECKOUT [--people 250 100 80] [--jobs 6]
Each made-up head is an ellipsoid with the real structures' label numbers inside it; every structure has its own size in each person, both scans show it, and the made-up FreeSurfer
volumes follow the voxel counts. IDs look like ADNI's (site 900 does not exist), so that the leak check has something to find. The networks have random weights."""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
C = HERE.parent
sys.path[:0] = [str(C.parent), str(C.parents[2])]
import adni_bank as B  # noqa: E402

GRID, AFFINE = (181, 217, 181), np.array([[1.0, 0, 0, -90], [0, 1.0, 0, -126], [0, 0, 1.0, -72], [0, 0, 0, 1]])
# name: (label right, label left, |x|, y, z in mm, radii in mm, T1, FLAIR, FreeSurfer column right, left)
PAIRS = {"thalamus": (59, 60, 12, -18, 8, (10, 14, 9), .85, .75, "ST120SV", "ST61SV"), "caudate": (36, 37, 13, 12, 12, (5, 15, 9), .75, .8, "ST75SV", "ST16SV"),
         "putamen": (57, 58, 26, 4, 2, (5, 15, 9), .78, .75, "ST112SV", "ST53SV"), "pallidum": (55, 56, 19, -4, 0, (4, 8, 6), .92, .6, "ST101SV", "ST42SV"),
         "hippocampus": (47, 48, 27, -22, -14, (7, 17, 6), .7, .85, "ST88SV", "ST29SV"), "amygdala": (31, 32, 24, -3, -19, (7, 7, 7), .7, .88, "ST71SV", "ST12SV"),
         "accumbens": (23, 30, 9, 11, -8, (4, 5, 4), .72, .82, "ST70SV", "ST11SV"), "lateral ventricle": (51, 52, 9, -8, 21, (6, 28, 6), .2, .15, "ST96SV", "ST37SV"),
         "inferior lateral ventricle": (49, 50, 35, -24, -14, (3, 14, 3), .2, .15, "ST89SV", "ST30SV"), "cerebellum": (38, 39, 24, -62, -36, (22, 20, 16), .65, .85, "ST76SV", "ST17SV"),
         "cerebellar white matter": (40, 41, 18, -58, -36, (10, 9, 7), .98, .6, "ST77SV", "ST18SV")}
SINGLE = {"third ventricle": (4, 0, -14, 0, (3, 14, 9), .2, .15, "ST127SV"), "fourth ventricle": (11, 0, -44, -32, (6, 6, 9), .2, .15, "ST9SV"), "brain stem": (35, 0, -28, -36, (12, 11, 20), .95, .6, "ST1SV")}
COLUMNS = [v[8 + i] for v in PAIRS.values() for i in (0, 1)] + [v[7] for v in SINGLE.values()]
TAG = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_{}_scanonly_s{}"
SPLITS = ("train", "val", "test")


def parts():
    for r, l, x, y, z, rad, a, b, cr, cl in PAIRS.values():
        yield r, (x, y, z), rad, a, b, cr
        yield l, (-x, y, z), rad, a, b, cl
    for k, x, y, z, rad, a, b, c in SINGLE.values():
        yield k, (x, y, z), rad, a, b, c


def person(job):
    adni, segs, split, row, name, seed, has_map = job
    r = np.random.default_rng([410, seed])
    at = [np.arange(n, dtype=np.float32) + o for n, o in zip(GRID, AFFINE[:3, 3])]
    ball = lambda c, rad: sum(((g - m) / s) ** 2 for g, m, s in zip(np.ix_(*at), c, rad)) <= 1
    head, move = float(np.exp(r.normal(0, .04))), r.normal(0, 1.0, 3)
    brain = ball(np.array([0, -18, 8]) + move, np.array([66, 84, 62]) * head)
    lab = np.zeros(GRID, np.int16)
    side = np.where(at[0] > 0, 44, 45).astype(np.int16)[:, None, None]
    lab[brain] = np.broadcast_to(side, GRID)[brain]
    shell = brain & ~ball(np.array([0, -18, 8]) + move, np.array([58, 76, 54]) * head)
    lab[shell] = np.broadcast_to(np.where(at[0] > 0, 120, 121).astype(np.int16)[:, None, None], GRID)[shell]
    look = [np.zeros(GRID, np.float32), np.zeros(GRID, np.float32)]
    for v, (inner, outer) in enumerate(((1.0, .68), (.6, .85))):
        look[v][brain], look[v][shell] = inner, outer
    size = {}
    for k, c, rad, a, b, col in parts():
        own = np.exp(r.normal(0, .12 if a > .3 else .35) / 3)
        m = ball(np.array(c) + move, np.array(rad) * head * own) & brain
        lab[m], look[0][m], look[1][m] = k, a, b
        size[k, col] = 0
    counts = np.bincount(lab.ravel(), minlength=256)
    for v, view in enumerate(("t1", "flair")):
        x = np.where(brain, look[v] * 100 + r.normal(0, 6, GRID), 0).astype(np.float32)
        small, on = B.block_mean(x, brain, 2)
        np.load(adni / f"bank_n4_96/{split}_{view}.npy", mmap_mode="r+")[row] = B.standardize(B.centre_box(small, 96), B.centre_box(on, 96))
    if has_map:
        (segs / name).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(lab, AFFINE), segs / name / f"{name}_seg.nii.gz")
    return {col: float(counts[k]) for k, col in size}, float(brain.sum())


def standard(raw, names, rows, held):
    """As stage 138's table: log(1 + v) without what a line in log head size gives (training people), then scaled."""
    x = np.array([raw[i] for i in rows])
    y, X = np.log1p(x[:, :-1]), np.c_[np.ones(len(x)), np.log(x[:, -1])]
    y = y - X @ np.linalg.lstsq(X[~held], y[~held], rcond=None)[0]
    return np.asfortranarray((y - y[~held].mean(0)) / y[~held].std(0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkout")
    p.add_argument("--people", type=int, nargs=3, default=(250, 100, 80))
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    root = Path(a.checkout)
    adni, segs, r = root / "out/burden_feasibility_20261102/adni", root / "data/ADNI_synthseg_segs_mni", np.random.default_rng(410)
    for d in ("bank_n4_96", "stage105", "stage138", "stage384/local", "logs", "runs"):
        (adni / d).mkdir(parents=True, exist_ok=True)
    total = sum(a.people)
    ids = np.array([f"900_S_{i:04d}" if i % 3 else f"900_S_{i:05d}" for i in range(1, total + 1)], dtype="<U11")
    cuts = np.cumsum((0, *a.people))
    jobs, has_map = [], r.random(total) < .65
    for s, n, first in zip(SPLITS, a.people, cuts):
        np.save(adni / f"bank_n4_96/{s}_ids.npy", ids[first : first + n])
        for v in ("t1", "flair"):
            np.lib.format.open_memmap(adni / f"bank_n4_96/{s}_{v}.npy", "w+", np.float16, (n, 96, 96, 96))
        jobs += [(adni, segs, s, i, ids[first + i], int(first + i), bool(has_map[first + i])) for i in range(n)]
    (adni / "bank_n4_96/bank_meta.json").write_text(json.dumps({"made": "world410.py", "input_grid": {"shape": GRID, "affine": AFFINE.tolist()}, "block": 2, "res": 96}))
    with ProcessPoolExecutor(a.jobs) as pool:
        made = list(pool.map(person, jobs, chunksize=4))
    names = [x["name"] for x in json.loads((C / "stage371/measures371.json").read_text())["measures"]]
    full = np.exp(r.normal(8, .15, (total, len(names))))
    icv = np.array([m[1] for m in made])
    truth = {c: np.array([m[0][c] for m in made]) for c in COLUMNS}
    for c, x in truth.items():
        full[:, names.index(c)] = x * np.exp(r.normal(0, .04, total))
    n_train = a.people[0]
    rows = np.sort(np.r_[r.choice(n_train, int(.6 * n_train), replace=False), n_train + r.choice(total - n_train, int(.63 * (total - n_train)), replace=False)])
    at = np.sort(r.choice(len(rows), int(.8 * len(rows)), replace=False))
    raw = {}  # the volumes and head size of each bank person's first exam, as written in the table below
    keep = lambda: np.savez(adni / "stage384/local/people.npz", y=standard(raw, names, rows, rows >= n_train), rows=rows, held=rows >= n_train, seed=np.int64(42), cov=r.standard_normal((len(at), 60)), at=at, n_train=np.int64(n_train))
    np.save(adni / "stage384/ids.npy", ids)
    columns = json.loads((HERE / "freesurfer_columns.json").read_text())
    with open(adni / "stage138/freesurfer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, restval="")
        w.writeheader()
        for i, who in enumerate([*ids, *(f"901_S_{j:04d}" for j in range(300))]):  # the last 300 are in no bank
            base = full[i] if i < total else np.exp(r.normal(8, .15, len(names)))
            for visit, day in enumerate(("2020-01-10", "2020-01-10", "2021-01-05")[: 1 + int(r.integers(0, 3))]):
                got = {c: round(x, 2) for c, x in zip(names, base * np.exp(r.normal(0, .03, len(names))))}
                head = round(float(icv[i] * 1200 if i < total else 1.5e6) * float(np.exp(r.normal(0, .01))))
                if i < total and not visit:
                    raw[i] = [got[c] for c in names] + [head]
                w.writerow({"PTID": who, "RID": i, "RUNDATE": "2021-06-01", "VISCODE": f"v{visit}", "VISCODE2": f"m{12 * visit:02d}", "IMAGEUID": 100000 + 10 * i + visit, "FIELD_STRENGTH": "3T", "EXAMDATE": day, "FSVER": "7.2.0",
                            "OVERALLQC": "", "ST10CV": head, **got})
    keep()
    with open(adni / "stage105/anchors.csv", "w", newline="") as f:
        cols = "subject,t1_file,t1_image_id,t1_date,t1_rule,flair_file,flair_image_id,flair_date,pair_gap_days,fs_match,fs_imageuid,fs_examdate,fs_gap_days,fsver,field_strength,phase,overallqc,icv,brain,ventricle,hippocampus,thickness,wmh,asymmetry".split(",")
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        used = set(rows)
        for i, who in enumerate(ids):
            w.writerow({"subject": who, "t1_image_id": 100000 + 10 * i, "t1_date": "2020-01-10", "fs_match": "image" if i in used else "none", "fs_imageuid": f"{100000 + 10 * i}.0" if i in used else "",
                        "field_strength": "3T", "icv": raw[i][-1], "fsver": "7.2.0"})
    print("MADE", total, "people;", int(has_map.sum()), "maps;", len(rows), "with measures,", int((rows >= n_train).sum()), "of them new", flush=True)


if __name__ == "__main__":
    main()
