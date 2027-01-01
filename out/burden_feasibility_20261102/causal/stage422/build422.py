"""Stage 422 part A (rules: NOTES.md): bank_n4_192 with each FLAIR lined up to its own T1. Runs on the cluster, CPU only.

    python build422.py build ADNI --once DIR --aligned DIR --original DIR --labels CSV --out DIR [--workers 30]
    python build422.py offsets ADNI --once DIR --aligned DIR --original DIR --labels CSV --out DIR [--workers 30]

T1 arrays and people files are links to the old set; FLAIR rows go through adni_bank.prepare with the old settings. A person's
FLAIR is the one-step file (--once), else stage 224's aligned file, else (the held-back people) the old row unchanged.
OUT gets group numbers only; kept.csv (one row a person) stays inside the new set.
"""

import argparse
import csv
import json
import logging
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import adni_bank as B

SPLITS = ("train", "val", "test")
OLD, NEW = "bank_n4_192", "bank_n4_192_aligned"
CHECK, TWICE = 8, 40  # people per split for gate G1, and for the sharpness of the twice-resampled FLAIR


def items_of(root, labels):
    logging.disable(logging.WARNING)  # load_data names people in its warnings
    items, _, _ = B.resolve(root, labels, None)
    logging.disable(logging.NOTSET)
    return {str(i["subject"]): i for i in items}


def sources(a, ids):
    """Per person (item for prepare or None, source name)."""
    aligned, out = items_of(a.aligned, a.labels), {}
    for s in ids:
        item = aligned.get(s)
        if item is None or os.path.islink(item["z_image"]) or not (Path(item["z_image"]).parent / "flair_to_t1.tfm").exists():
            out[s] = (None, "unaligned")
            continue
        once = Path(a.once) / s / "t2" / os.path.basename(item["z_image"])
        out[s] = (dict(item, z_image=str(once)), "one step") if once.exists() else (item, "two steps")
    return out


def row_of(item, settings):
    return B.prepare(item, "flair", settings)[0].astype(np.float16)


def edges(x, inside):
    """Mean absolute difference between neighbouring voxels, both inside."""
    x, total, n = x.astype(np.float32), 0.0, 0
    for k in range(3):
        both = np.logical_and(np.take(inside, range(1, x.shape[k]), k), np.take(inside, range(x.shape[k] - 1), k))
        total += float(np.abs(np.diff(x, axis=k))[both].sum())
        n += int(both.sum())
    return total / n


def check_row(job):
    item, path, i, settings = job
    return bool(np.array_equal(row_of(item, settings), np.load(path, mmap_mode="r")[i]))


def write_row(job):
    from scipy.ndimage import binary_erosion

    item, twice, old, new, t1, i, settings = job
    before = np.array(np.load(old, mmap_mode="r")[i])
    out = before if item is None else row_of(item, settings)
    target = np.load(new, mmap_mode="r+")
    target[i] = out
    target.flush()
    head = np.array(np.load(t1, mmap_mode="r")[i]) != 0

    def dice(x):
        return 2 * float((head & (x != 0)).sum()) / float(head.sum() + (x != 0).sum())

    got = dict(finite=bool(np.isfinite(out).all()), same=bool(np.array_equal(before, out)), dice_old=dice(before), dice_new=dice(out))
    if item is not None:
        inside = binary_erosion((before != 0) & (out != 0), iterations=2)
        got["sharp_old"], got["sharp_new"] = edges(before, inside), edges(out, inside)
        if twice is not None:
            got["sharp_twice"] = edges(row_of(twice, settings), inside)
    return got


def link(source, target):
    os.symlink(os.path.relpath(source, target.parent), target)


def build(a):
    t0, adni = time.time(), Path(a.adni)
    old, new, part = adni / OLD, adni / NEW, adni / (NEW + ".part")
    if new.exists():
        raise SystemExit("the new set exists already")
    if part.exists():
        part.rename(adni / f"{NEW}.stopped_{time.strftime('%m%d_%H%M%S')}")
    meta = json.loads((old / "bank_meta.json").read_text())
    settings = dict(bias_correction=meta["bias_correction"], k=int(meta["block"]), res=int(meta["res"]), spacing=float(meta["spacing_mm"]))
    ids = {sp: np.load(old / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
    where = sources(a, [s for sp in SPLITS for s in ids[sp]])
    report = dict(settings=settings, people={sp: len(ids[sp]) for sp in SPLITS},
                  flair={sp: dict(Counter(where[s][1] for s in ids[sp])) for sp in SPLITS})
    with np.load(adni / "stage384/local/people.npz") as d:
        everyone = np.concatenate([ids[sp] for sp in SPLITS])
        scored = everyone[d["rows"][d["held"].astype(bool)]]
    report["flair"]["new people scored"] = dict(Counter(where[s][1] for s in scored))
    print(json.dumps(report), flush=True)
    changed = [s for s in where if where[s][1] != "unaligned"]
    fallback = sum(where[s][1] == "two steps" for s in changed)
    if fallback > 0.05 * len(changed):
        raise SystemExit(f"stop: {fallback} of {len(changed)} people need the twice-resampled FLAIR")

    rng, original = np.random.default_rng(422), items_of(a.original, a.labels)
    with ProcessPoolExecutor(a.workers) as ex:
        picks = [(sp, int(i)) for sp in SPLITS for i in rng.choice(len(ids[sp]), min(CHECK, len(ids[sp])), replace=False)]
        same = list(ex.map(check_row, [(original[ids[sp][i]], str(old / f"{sp}_flair.npy"), i, settings) for sp, i in picks]))
        report["G1"] = dict(people=len(same), equal=sum(same))
        print("G1", report["G1"], f"{time.time() - t0:.0f} s", flush=True)
        if not all(same):
            raise SystemExit("G1 fails: the old rows do not come back")
        part.mkdir()
        jobs, who = [], []
        aligned = items_of(a.aligned, a.labels)
        for sp in SPLITS:
            shape = np.load(old / f"{sp}_flair.npy", mmap_mode="r").shape
            np.lib.format.open_memmap(part / f"{sp}_flair.npy", mode="w+", dtype=np.float16, shape=shape).flush()
            some = set(rng.choice(len(ids[sp]), min(TWICE, len(ids[sp])), replace=False).tolist())
            for i, s in enumerate(ids[sp]):
                item, source = where[s]
                twice = aligned[s] if source == "one step" and i in some else None
                jobs.append((item, twice, str(old / f"{sp}_flair.npy"), str(part / f"{sp}_flair.npy"), str(old / f"{sp}_t1.npy"), i, settings))
                who.append((s, sp, i, source))
        rows = []
        for r in ex.map(write_row, jobs):
            rows.append(r)
            if len(rows) % 200 == 0:
                print(f"{len(rows)} of {len(jobs)} FLAIRs, {time.time() - t0:.0f} s", flush=True)

    for sp in SPLITS:
        link(old / f"{sp}_t1.npy", part / f"{sp}_t1.npy")
        link(old / f"{sp}_ids.npy", part / f"{sp}_ids.npy")
    link(old / "manifest.csv", part / "manifest.csv")
    wrong = []
    for sp in SPLITS:
        x, y = np.load(part / f"{sp}_t1.npy", mmap_mode="r"), np.load(old / f"{sp}_t1.npy", mmap_mode="r")
        if x.shape != y.shape or x.dtype != y.dtype or not all(np.array_equal(x[i], y[i]) for i in range(len(y))):
            wrong.append(f"{sp} T1")
        if not np.array_equal(np.load(part / f"{sp}_ids.npy", allow_pickle=True).astype(str), ids[sp]):
            wrong.append(f"{sp} people")
    kept = [r["same"] for r, w in zip(rows, who) if w[3] == "unaligned"]
    moved = [r["same"] for r, w in zip(rows, who) if w[3] != "unaligned"]
    report["G2"] = dict(finite=all(r["finite"] for r in rows), t1_and_people="equal" if not wrong else wrong,
                        unaligned_rows_equal=[sum(kept), len(kept)], aligned_rows_left_equal=[sum(moved), len(moved)])
    print("G2", report["G2"], flush=True)
    if wrong or not report["G2"]["finite"] or not all(kept) or any(moved):
        raise SystemExit("G2 fails")
    ratio = np.array([r["sharp_new"] / r["sharp_old"] for r in rows if "sharp_new" in r])
    two = np.array([r["sharp_twice"] / r["sharp_old"] for r in rows if "sharp_twice" in r])
    same40 = np.array([r["sharp_new"] / r["sharp_old"] for r in rows if "sharp_twice" in r])
    report["sharpness"] = dict(people=len(ratio), new_over_old=np.quantile(ratio, [0.5, 0.1, 0.9]).tolist(), in_the_same_as_twice=float(np.median(same40)),
                               twice_people=len(two), twice_over_old=np.quantile(two, [0.5, 0.1, 0.9]).tolist() if len(two) else None)
    report["brain_overlap"] = {k: np.quantile([r[f"dice_{k}"] for r in rows], [0.5, 0.1]).tolist() for k in ("old", "new")}
    meta["stage422"] = dict(from_=OLD, once=str(a.once), aligned=str(a.aligned), counts=report["flair"], t1="links to the old set", residuals="none",
                            created=time.strftime("%Y-%m-%d %H:%M"))
    (part / "bank_meta.json").write_text(json.dumps(meta, indent=1))
    with open(part / "kept.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "split", "row", "flair"])
        w.writerows(who)
    part.rename(new)
    report["minutes"] = (time.time() - t0) / 60
    save(a, "bank.json", report)
    print("BUILD422 DONE", flush=True)


def save(a, name, report):
    text = json.dumps(report, indent=1, allow_nan=False)
    assert "_S_" not in text
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / name).write_text(text + "\n")
    print(text, flush=True)


def offset(job):
    """Stage 224's measure: how far its fit still moves this FLAIR (mean over 4,000 brain points; deep-grey points)."""
    import SimpleITK as sitk

    import coreg224 as C

    item, tfm = job
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    fixed, moving = sitk.ReadImage(item["image"], sitk.sitkFloat32), sitk.ReadImage(item["z_image"], sitk.sitkFloat32)
    mask = sitk.ReadImage(item["mask_image"], sitk.sitkUInt8) > 0
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(mask, sitk.sitkUInt8))
    inside = sitk.GetArrayFromImage(mask).astype(bool)
    at = np.argwhere(inside)[np.random.default_rng(0).choice(int(inside.sum()), C.BRAIN_SAMPLE, replace=False)][:, ::-1]
    brain, deep = [fixed.TransformIndexToPhysicalPoint([int(v) for v in p]) for p in at], [C.lps(p) for p in C.POINTS["DGM"]]
    left = C.register(sitk, fixed, moving, mask, stats.GetCentroid(1), (0.0, 0.0, 0.0), 5)
    before = C.as_euler(sitk, sitk.ReadTransform(tfm))
    return [float(C.displacements(t, p).mean()) for t in (before, left) for p in (brain, deep)]


def offsets(a):
    t0, adni = time.time(), Path(a.adni)
    ids = [s for sp in SPLITS for s in np.load(adni / NEW / f"{sp}_ids.npy", allow_pickle=True).astype(str)]
    where, aligned = sources(a, ids), items_of(a.aligned, a.labels)
    jobs = [(where[s][0], str(Path(aligned[s]["z_image"]).parent / "flair_to_t1.tfm")) for s in ids if where[s][0] is not None]
    with ProcessPoolExecutor(a.workers) as ex:
        x = np.array(list(ex.map(offset, jobs)))
    names = ("whole brain before", "deep grey before", "whole brain after", "deep grey after")
    report = {k: dict(median=float(np.median(v)), p90=float(np.quantile(v, 0.9)), largest=float(v.max()), share_2mm=float((v >= 2).mean())) for k, v in zip(names, x.T)}
    failed = int((x[:, 2] >= 0.3).sum())
    save(a, "offsets.json", dict(people=len(x), not_measured_unaligned=len(ids) - len(x), failed=failed, **report,
                                 good=bool(np.median(x[:, 3]) < 0.1 and (x[:, 3] >= 2).mean() <= 0.01), minutes=(time.time() - t0) / 60))
    print("OFFSETS422 DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("build", "offsets"))
    p.add_argument("adni")
    for name in ("once", "aligned", "original", "labels", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--workers", type=int, default=30)
    args = p.parse_args()
    dict(build=build, offsets=offsets)[args.cmd](args)
