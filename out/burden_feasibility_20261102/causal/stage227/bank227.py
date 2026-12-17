"""Stage 227's bank (rules in causal/stage227/NOTES.md, written 16 Dec before any code or result): the 2 mm bank's FLAIR
half rebuilt from stage 224's aligned FLAIRs.

The old bank's subjects and row order per split, minus the subjects stage 224 held back; T1 rows copied from the old
bank; FLAIR rows recomputed from the aligned FLAIR and its aligned mask with adni_bank.prepare and the old bank's
settings. Files resolve as adni_bank resolves them (utils.utils.load_data on the labels CSV), once under the original
data root and once under the aligned root.

Gates (each stops before anything is written to NEW): G1, prepare on the original FLAIR reproduces the old bank's row
for CHECK_PER_SPLIT subjects per split (largest absolute difference under G1_TOL); G2, the new ids are the old ids minus
the dropped, in order, each dropped subject on the held-back list, every kept subject's aligned FLAIR present under
the same file name, the T1 rows equal to the old rows byte for byte; G3, the median 2 mm-box Dice of T1 and FLAIR brain
voxels (non-zero) rises over the kept subjects.

    python bank227.py NEW --old OLD --original-root DIR --aligned-root DIR --labels CSV --held-back TXT
        [--summary SUMMARY.json] [--workers 8]

Writes NEW/{split}_{t1,flair,ids}.npy, NEW/bank_meta.json (the old meta plus a "stage227" block) and NEW/kept.csv
(subject, split, old row, new row; stays on the cluster). --summary gets the aggregates only (no subject IDs).
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import adni_bank as B

STAGE = 227
SPLITS = ("train", "val", "test")
CHECK_PER_SPLIT = 8
CHECK_SEED = 227
G1_TOL = 0.01


def settings_of(meta):
    return {"bias_correction": meta["bias_correction"], "k": int(meta["block"]), "res": int(meta["res"]),
            "spacing": float(meta["spacing_mm"])}


def items_by_subject(root, labels):
    import logging

    logging.disable(logging.WARNING)  # load_data names unresolved subjects in its warnings; keep IDs out of the log
    items, _, _ = B.resolve(root, labels, None)
    logging.disable(logging.NOTSET)
    if not all("mask_z_image" in it for it in items):
        raise SystemExit(f"stage {STAGE} stops: {root} has no FLAIR mask for every subject")
    return {str(it["subject"]): it for it in items}


def flair_row(job):
    item, settings = job
    x, _ = B.prepare(item, "flair", settings)
    return x.astype(np.float16)


def dice(a, b):
    return 2 * float((a & b).sum()) / max(float(a.sum() + b.sum()), 1.0)


def build(a):
    t0 = time.time()
    old, new = Path(a.old), Path(a.new)
    if new.exists() and any(new.iterdir()):
        raise SystemExit(f"stage {STAGE} stops: {new} exists and is not empty")
    meta = json.loads((old / "bank_meta.json").read_text())
    settings = settings_of(meta)
    held = {s.strip() for s in Path(a.held_back).read_text().split() if s.strip()}
    report = {"stage": STAGE, "part": "bank", "settings": settings, "held_back_listed": len(held)}

    def stop(reason):
        report["stopped"] = reason
        if a.summary:
            Path(a.summary).write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    old_ids = {sp: np.load(old / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
    keep = {sp: np.array([s not in held for s in old_ids[sp]]) for sp in SPLITS}
    new_ids = {sp: old_ids[sp][keep[sp]] for sp in SPLITS}
    report["rows"] = {sp: {"old": int(len(old_ids[sp])), "dropped": int((~keep[sp]).sum()),
                           "new": int(len(new_ids[sp]))} for sp in SPLITS}
    report["dropped_in_bank"] = int(sum((~keep[sp]).sum() for sp in SPLITS))
    print(f"{time.strftime('%H:%M')} rows {report['rows']}", flush=True)

    orig = items_by_subject(a.original_root, a.labels)
    aligned = items_by_subject(a.aligned_root, a.labels)
    # G2: every bank subject resolves under both roots, under the same FLAIR file name; every kept one is aligned
    for sp in SPLITS:
        for s, k in zip(old_ids[sp], keep[sp]):
            if s not in orig:
                stop(f"a {sp} bank subject does not resolve under the original root")
            if not k:
                continue
            if s not in aligned:
                stop(f"a kept {sp} subject does not resolve under the aligned root")
            o, n = orig[s], aligned[s]
            if os.path.basename(o["z_image"]) != os.path.basename(n["z_image"]) or \
                    os.path.basename(o["mask_z_image"]) != os.path.basename(n["mask_z_image"]):
                stop(f"a kept {sp} subject's aligned FLAIR has another file name")
            tfm = os.path.join(os.path.dirname(n["z_image"]), "flair_to_t1.tfm")
            if os.path.islink(n["z_image"]) or not os.path.exists(tfm):
                stop(f"a kept {sp} subject's FLAIR under the aligned root is not an aligned one")

    # G1: prepare on the original FLAIR reproduces the old bank's rows
    rng = np.random.default_rng(CHECK_SEED)
    picks = [(sp, int(i)) for sp in SPLITS
             for i in rng.choice(len(old_ids[sp]), min(CHECK_PER_SPLIT, len(old_ids[sp])), replace=False)]
    with ProcessPoolExecutor(a.workers) as ex:
        again = list(ex.map(flair_row, [(orig[old_ids[sp][i]], settings) for sp, i in picks]))
    diffs, exact = [], 0
    for (sp, i), x in zip(picks, again):
        y = np.load(old / f"{sp}_flair.npy", mmap_mode="r")[i]
        d = float(np.abs(x.astype(np.float32) - np.asarray(y, np.float32)).max())
        diffs.append(d)
        exact += int(np.array_equal(x, y))
    report["G1"] = {"subjects": len(picks), "max_abs_diff": max(diffs), "exactly_equal": exact, "tol": G1_TOL}
    print(f"{time.strftime('%H:%M')} G1: {len(picks)} original FLAIRs recomputed; largest difference {max(diffs):.2e}; "
          f"{exact} exactly equal", flush=True)
    if max(diffs) >= G1_TOL:
        stop(f"G1: prepare does not reproduce the old bank's FLAIR rows (largest difference {max(diffs):.4f})")

    # the new FLAIR rows
    jobs = [(aligned[s], settings) for sp in SPLITS for s in new_ids[sp]]
    print(f"{time.strftime('%H:%M')} {len(jobs)} aligned FLAIRs, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(flair_row, jobs, chunksize=4))
    if not all(np.isfinite(r.astype(np.float32)).all() for r in rows):
        stop("an aligned FLAIR row is not finite")

    # G2 (T1 rows) and G3, before writing
    at, dice_old, dice_new, t1 = 0, [], [], {}
    flair = {}
    for sp in SPLITS:
        ot = np.load(old / f"{sp}_t1.npy", mmap_mode="r")
        of = np.load(old / f"{sp}_flair.npy", mmap_mode="r")
        idx = np.flatnonzero(keep[sp])
        t1[sp] = np.asarray(ot[idx]) if len(idx) else np.zeros((0,) + ot.shape[1:], ot.dtype)
        if not all(np.array_equal(t1[sp][j], ot[i]) for j, i in enumerate(idx)):
            stop(f"G2: the {sp} T1 rows are not the old rows")
        flair[sp] = np.stack(rows[at:at + len(idx)]) if len(idx) else np.zeros_like(t1[sp])
        at += len(idx)
        for j, i in enumerate(idx):
            b1 = t1[sp][j] != 0
            dice_old.append(dice(b1, np.asarray(of[i]) != 0))
            dice_new.append(dice(b1, flair[sp][j] != 0))
    report["G2"] = {"t1_rows_equal": True, "ids": "old minus dropped, in order"}
    report["G3"] = {"box_dice_median_old": float(np.median(dice_old)), "box_dice_median_new": float(np.median(dice_new)),
                    "box_dice_p10_old": float(np.percentile(dice_old, 10)),
                    "box_dice_p10_new": float(np.percentile(dice_new, 10))}
    print(f"{time.strftime('%H:%M')} G3: box Dice median {report['G3']['box_dice_median_old']:.4f} -> "
          f"{report['G3']['box_dice_median_new']:.4f}", flush=True)
    if not report["G3"]["box_dice_median_new"] > report["G3"]["box_dice_median_old"]:
        stop("G3: the median box Dice of T1 and FLAIR brain voxels does not rise")
    report["flair_change"] = {"mean_abs_z": float(np.mean([np.abs(flair[sp].astype(np.float32) -
                                                                  np.asarray(np.load(old / f"{sp}_flair.npy",
                                                                                     mmap_mode="r")[keep[sp]],
                                                                             np.float32)).mean()
                                                           for sp in SPLITS if keep[sp].any()]))}

    new.mkdir(parents=True, exist_ok=True)
    for sp in SPLITS:
        for name, arr in (("t1", t1[sp]), ("flair", flair[sp]), ("ids", new_ids[sp])):
            tmp = new / f"{sp}_{name}.part.npy"
            np.save(tmp, arr)
            os.replace(tmp, new / f"{sp}_{name}.npy")
    with open(new / "kept.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "split", "old_row", "new_row"])
        for sp in SPLITS:
            for j, i in enumerate(np.flatnonzero(keep[sp])):
                w.writerow([old_ids[sp][i], sp, int(i), j])
    meta = dict(meta)
    meta["stage227"] = {"from": str(old), "aligned_root": str(a.aligned_root), "original_root": str(a.original_root),
                        "held_back": str(a.held_back), "rows": report["rows"],
                        "flair": "stage 224's aligned FLAIR and mask through adni_bank.prepare; T1 rows copied",
                        "created": time.strftime("%Y-%m-%d %H:%M")}
    meta["counts"] = {sp: dict(meta["counts"][sp], kept=int(len(new_ids[sp])),
                               dropped_stage227=int((~keep[sp]).sum())) for sp in SPLITS}
    (new / "bank_meta.json").write_text(json.dumps(meta, indent=1))
    report["seconds"] = time.time() - t0
    report["done"] = True
    if a.summary:
        text = json.dumps(report, indent=1)
        assert "_S_" not in text
        Path(a.summary).write_text(text + "\n")
    print(f"{time.strftime('%H:%M')} BANK227 DONE", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("new")
    p.add_argument("--old", required=True)
    p.add_argument("--original-root", required=True)
    p.add_argument("--aligned-root", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--held-back", required=True)
    p.add_argument("--summary")
    p.add_argument("--workers", type=int, default=8)
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
