"""Stage 439: the ADNI people the readers are fitted on, made again on this PC from the ADNI scans that are already here (no per-person file is copied from the cluster).

  python adni439.py table       who is in which split (adni_bank.py's rule), the FreeSurfer row of each: manifest.csv, anchors.csv
  python adni439.py people      the paper's 710 + 272 people and their 253 measures (stage 371's table), and age: people.npz
  python adni439.py scans [W]   their T1 and FLAIR prepared with bank_n4_96's settings, and the first 200 training rows (mask and scale of the second channel)
Files with rows of people are in /data/natalia/stage439/local, outside the repository; prints counts and hashes only.
"""
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
D = Path(__file__).resolve().parents[2]
L = Path("/data/natalia/stage439/local")
SCANS, LABELS = "/data/natalia/ADNI_stripped_masks", Path.home() / "projects/nmpevqvae/labels_cleaned_3class.csv"
FREESURFER = Path.home() / "projects/siemens/data_adni/freesurfer.csv"
sys.path[:0] = [str(D / f"causal/{x}") for x in "stage344 stage339 stage328 stage331 stage323 stage318 stage305 stage304/quick stage281 stage260 stage251 stage371 stage208".split()] + [str(D / x) for x in ("stage187", "stage90", "causal/stage187", "causal/stage90")] + [str(D), str(D.parent / "regional_pilot_20261028/shim"), str(D.parents[1])]
import numpy as np  # noqa: E402

import adni_bank as AB  # noqa: E402

SPLITS = ("train", "val", "test")
SETTINGS = {"bias_correction": "n4", "k": 2, "res": 96, "spacing": 2}


def items_of():
    items, _, label_map = AB.resolve(SCANS, LABELS, None)
    return items, AB.subject_level_split(items, val_frac=.2, test_frac=.1, seed=0)


def table():
    import adni_anchors as A
    import longitudinal_ida_ids as ida

    items, split = items_of()
    voxel_ml = 1e-3
    with ProcessPoolExecutor(3) as pool:
        m = dict(pool.map(AB.qc, [(i, it, voxel_ml) for i, it in enumerate(items)], chunksize=8))
    out = []
    for s in SPLITS:
        n = 0
        for i in split[s]:
            bad = m[i]["mask_dice"] < AB.BRAIN_DICE or min(m[i]["mask_ml_t1"], m[i]["mask_ml_flair"]) < AB.BRAIN_ML
            out.append({"subject": items[i]["subject"], "split": s, "row": -1 if bad else n, "excluded": int(bad), "t1_file": os.path.basename(items[i]["image"]), "flair_file": os.path.basename(items[i]["z_image"]), **{k: items[i][k] for k in ("image", "z_image", "mask_image", "mask_z_image")}})
            n += not bad
    with open(L / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, out[0].keys())
        w.writeheader(), w.writerows(out)
    h = lambda k: hashlib.sha256("\n".join(",".join(str(x[c]) for c in k) for x in out).encode()).hexdigest()
    print(len(out), h(("subject", "split", "row")), h(("subject", "t1_file", "flair_file")), flush=True)
    A.table(L / "anchors.csv", FREESURFER, ida.REGISTERED, ida.RAW)
    print("anchors", hashlib.sha256((L / "anchors.csv").read_bytes()).hexdigest())


def ids():
    m = [r for r in csv.DictReader(open(L / "manifest.csv")) if r["excluded"] == "0"]
    return [np.array([r["subject"] for r in m if r["split"] == s]) for s in SPLITS], m


def people():
    import all371 as X

    who, m = ids()
    names, rows, y, held, _ = X.table([who[0], np.concatenate(who[1:])], SimpleNamespace(anchors=L / "anchors.csv", freesurfer=FREESURFER, manifest=L / "manifest.csv"))
    y = y[:, [names.index(x) for x in X.NAMES]]
    age = {}
    want = {r["subject"]: r for r in csv.DictReader(open(L / "anchors.csv"))}
    for r in csv.DictReader(open(Path.home() / "projects/siemens/data_adni/demographics.csv")):
        try:
            born, scan = float(r["PTDOBYY"]) if len(r["PTDOBYY"]) == 4 else float(r["PTDOBYY"][:4]), want[r["PTID"]]["t1_date"]
            age[r["PTID"]] = int(scan[:4]) + (int(scan[5:7]) - .5) / 12 - born - .5
        except (KeyError, ValueError, TypeError):
            pass
    every = np.concatenate(who)
    a = np.array([age.get(s, np.nan) for s in every[rows]])
    np.savez(L / "people.npz", rows=rows, y=y, held=held, names=X.NAMES, age=a)
    print(f"{(~held).sum()} + {held.sum()} people, {y.shape[1]} measures; age known for {np.isfinite(a).sum()}, median {np.nanmedian(a):.1f}, range {np.nanmin(a):.0f} to {np.nanmax(a):.0f}")


def one(job):
    i, r, view = job
    done = np.load(L / f"done_{view}.npy", mmap_mode="r+")
    if done[i]:
        return
    a = np.load(L / f"scan_{view}.npy", mmap_mode="r+")
    a[i] = AB.prepare(r, view, SETTINGS)[0]
    a.flush()
    done[i] = True
    done.flush()


def scans(workers):
    from prep439 import space

    _, m = ids()
    rows = np.load(L / "people.npz")["rows"]
    use = np.unique(np.r_[rows, np.arange(200)])
    np.save(L / "scan_rows.npy", use)
    for v in ("t1", "flair"):
        if not (L / f"done_{v}.npy").exists():
            np.lib.format.open_memmap(L / f"scan_{v}.npy", "w+", np.float16, (len(use), 96, 96, 96)).flush()
            np.lib.format.open_memmap(L / f"done_{v}.npy", "w+", bool, (len(use),)).flush()
    jobs, t0 = [(k, m[i], v) for k, i in enumerate(use) for v in ("t1", "flair")], time.time()
    with ProcessPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(one, jobs), 1):
            if n % 100 == 0 or n == len(jobs):
                space()
                print(f"{time.strftime('%H:%M')} {n}/{len(jobs)} {(time.time() - t0) / 60:.0f} min", flush=True)
    first = lambda v: [hashlib.sha256(np.load(L / f"scan_{v}.npy", mmap_mode="r")[k].tobytes()).hexdigest()[:16] for k in (0, 1, 50, 100, 149)]
    print("SCANS READY", first("t1"), first("flair"), flush=True)


if __name__ == "__main__":
    scans(int((sys.argv + ["1"])[2])) if sys.argv[1] == "scans" else {"table": table, "people": people}[sys.argv[1]]()
