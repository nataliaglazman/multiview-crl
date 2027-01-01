"""Stage 319 (rules: causal/stage319/NOTES.md): the two-visit 2 mm bank.

People whose first visit and another visit at least 2 years away both passed the checks of 11 Dec 2026
(/data/natalia/longitudinal: one repeatable CPU registration path for every visit, each scan on its own). The other
visit is the furthest one. Every scan goes through adni_bank.prepare with bank_n4_96's settings.

  python visits319.py list                                    counts only
  python visits319.py build OUT [--workers 8] [--limit N]     resumable: finished scans are skipped
  python visits319.py check OUT                               every scan there and finite; who lines up with themselves

OUT holds visit1_t1.npy, visit1_flair.npy, visit2_t1.npy, visit2_flair.npy (people x 96 x 96 x 96, float16), done.npy
(people x visits x views), cut_ml.npy, bank.json, and people.csv, one row per person, which stays with the scans and
never enters the repository. The check adds alignment.npy (people x views: the correlation of a person's two visits at
4 mm) and keep.npy: the people whose visits line up. Each scan was registered on its own, and in some people one visit
is tilted or shifted; a person is kept if, in T1 and in FLAIR, the two visits correlate better than 99% of the pairs of
two different people do.
"""

import argparse
import csv
import glob
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

SCANS = Path("/data/natalia/longitudinal")
FREESURFER = Path.home() / "projects/siemens/data_adni/freesurfer.csv"
SETTINGS = {"bias_correction": "n4", "k": 2, "res": 96, "spacing": 2}
YEARS = 2.0
VISITS, VIEWS = ("visit1", "visit2"), ("t1", "flair")
KEEP_ABOVE, MOST_DROPPED, OVERLAP = 99, 0.20, 0.85  # percentile; share; the 1 mm masks already passed at .90
FIELDS = ("subject", "date1", "date2", "gap_years", "key1", "key2", "t1_1", "flair_1", "t1_2", "flair_2",
          "t1_mask_1", "flair_mask_1", "t1_mask_2", "flair_mask_2", "fs_uid1", "fs_uid2", "scanner1", "scanner2")


def one_file(pattern):
    found = sorted(glob.glob(str(pattern)))
    return found[0] if len(found) == 1 else None


def scan_files(row):
    """The stripped T1 and FLAIR of one visit and their brain masks, or None where a scan has not exactly one of each."""
    out = {}
    for view, folder in (("t1", "t1"), ("flair", "t2")):
        image = "stored" if row["visit"] == "visit1" else row[view]
        base = SCANS / row["visit"]
        out[view] = one_file(base / "stripped" / row["key"] / folder / image / "*_brain.nii.gz")
        out[f"{view}_mask"] = one_file(base / "masks" / row["key"] / folder / image / "*_brain_mask.nii.gz")
    return out if all(out.values()) else None


def scanner(row):
    """Maker, model and field strength from the T1's conversion notes; "" when they are missing."""
    image = "stored" if row["visit"] == "visit1" else row["t1"]
    notes = sorted(glob.glob(str(SCANS / row["visit"] / "nifti" / row["key"] / "t1" / image / "*.json")))
    if not notes:
        return ""
    d = json.loads(Path(notes[0]).read_text())
    parts = [d.get("Manufacturer"), d.get("ManufacturersModelName"), d.get("MagneticFieldStrength")]
    return " ".join(str(x).strip().replace(",", " ") for x in parts) if all(x is not None for x in parts) else ""


def years_between(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days / 365.25


def people(with_freesurfer=True):
    """(rows, counts): one row per person, in subject order."""
    first = {r["subject"]: r["date"] for r in csv.DictReader(open(SCANS / "manifest.csv")) if r["visit"] == "visit1"}
    usable = [r for r in csv.DictReader(open(SCANS / "selected.csv")) if r["usable"] == "True"]
    ones = {r["subject"]: r for r in usable if r["visit"] == "visit1"}
    far, counts = {}, Counter()
    for r in usable:
        if r["visit"] != "visit2" or r["subject"] not in ones:
            continue
        stamp = r["key"].split("__")[1]
        seen = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}"
        gap = years_between(first[r["subject"]], seen)
        if abs(gap) >= YEARS and (r["subject"] not in far or abs(gap) > abs(far[r["subject"]][1])):
            far[r["subject"]] = (r, gap, seen)
    counts["people with a usable visit 2 years or more away"] = len(far)
    by_image = by_subject = None
    if with_freesurfer:
        import adni_anchors as AA

        by_image, by_subject, _ = AA.freesurfer_rows(FREESURFER)
        ids = {(r["subject"], r["view"]): r["image"] for r in csv.DictReader(open(SCANS / "visit1_image_ids.csv"))}
    rows = []
    for subject in sorted(far):
        r2, gap, seen = far[subject]
        r1 = ones[subject]
        f1, f2 = scan_files(r1), scan_files(r2)
        if f1 is None or f2 is None:
            counts["left out: a scan without exactly one image and one mask"] += 1
            continue
        row = {"subject": subject, "date1": first[subject], "date2": seen, "gap_years": f"{gap:.4f}",
               "key1": r1["key"], "key2": r2["key"], "fs_uid1": "", "fs_uid2": "",
               "scanner1": scanner(r1), "scanner2": scanner(r2)}
        for n, f in ((1, f1), (2, f2)):
            for name, path in f.items():
                row[f"{name}_{n}"] = path
        if with_freesurfer:
            image1 = ids.get((subject, "t1"), "")
            for n, image, day in ((1, image1 if image1.startswith("I") else "", first[subject]), (2, r2["t1"], seen)):
                fs, rule, _ = AA.match(subject, {"image_id": image, "date": day}, by_image, by_subject)
                row[f"fs_uid{n}"] = "" if fs is None else fs["IMAGEUID"]
                counts[f"FreeSurfer at visit {n}: matched by {rule}"] += 1
        rows.append(row)
    counts["people in the bank"] = len(rows)
    counts["later visit is the second one"] = sum(float(r["gap_years"]) > 0 for r in rows)
    known = [r for r in rows if r["scanner1"] and r["scanner2"]]
    counts["scanner known at both visits"] = len(known)
    counts["same scanner model at both visits"] = sum(r["scanner1"] == r["scanner2"] for r in known)
    if with_freesurfer:
        counts["FreeSurfer at both visits"] = sum(bool(r["fs_uid1"] and r["fs_uid2"]) for r in rows)
    return rows, dict(counts)


def prepare_one(job):
    out, position, visit, row = job
    import adni_bank as AB

    n = visit + 1
    item = {"image": row[f"t1_{n}"], "z_image": row[f"flair_{n}"], "mask_image": row[f"t1_mask_{n}"],
            "mask_z_image": row[f"flair_mask_{n}"]}
    done = np.load(f"{out}/done.npy", mmap_mode="r+")
    cut = np.load(f"{out}/cut_ml.npy", mmap_mode="r+")
    for v, view in enumerate(VIEWS):
        if done[position, visit, v]:
            continue
        array = np.load(f"{out}/{VISITS[visit]}_{view}.npy", mmap_mode="r+")
        array[position], cut[position, visit, v] = AB.prepare(item, view, SETTINGS)
        array.flush()
        cut.flush()
        done[position, visit, v] = True
        done.flush()
    return position, visit


def build(out, workers, limit):
    out = Path(out)
    rows, counts = people()
    rows = rows[:limit]
    out.mkdir(parents=True, exist_ok=True)
    table = out / "people.csv"
    listed = "\n".join(",".join(str(r[f]) for f in FIELDS) for r in rows)
    if table.exists():
        kept = list(csv.DictReader(open(table)))
        if [tuple(r[f] for f in FIELDS) for r in kept] != [tuple(str(r[f]) for f in FIELDS) for r in rows]:
            raise SystemExit(f"REFUSED: {table} lists other people or scans; build into an empty folder")
    else:
        table.write_text(",".join(FIELDS) + "\n" + listed + "\n")
        n = len(rows)
        for visit in VISITS:
            for view in VIEWS:
                np.lib.format.open_memmap(out / f"{visit}_{view}.npy", "w+", np.float16, (n, 96, 96, 96)).flush()
        np.lib.format.open_memmap(out / "done.npy", "w+", bool, (n, 2, 2)).flush()
        np.lib.format.open_memmap(out / "cut_ml.npy", "w+", np.float32, (n, 2, 2)).flush()
    done = np.load(out / "done.npy")
    jobs = [(str(out), i, v, rows[i]) for i in range(len(rows)) for v in range(2) if not done[i, v].all()]
    print(f"{len(rows)} people, {len(jobs)} visits to prepare with {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for k, _ in enumerate(pool.map(prepare_one, jobs), 1):
            if k % 40 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} visits", flush=True)
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in (Path(__file__), ROOT / "adni_bank.py")}
    (out / "bank.json").write_text(json.dumps({"stage": 319, "settings": SETTINGS, "years": YEARS, "people": len(rows),
                                               "counts": counts, "code": sha}, indent=1))
    print("BUILT", json.dumps(counts), flush=True)


def at_4mm(array):
    """Every scan at 4 mm as a centred unit vector (people x voxels)."""
    x = np.stack([np.asarray(scan, np.float32).reshape(48, 2, 48, 2, 48, 2).mean((1, 3, 5)) for scan in array])
    x = x.reshape(len(x), -1)
    x -= x.mean(1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def check(out):
    """Every scan done and finite, T1 and FLAIR brains overlapping; writes alignment.npy and keep.npy (the rule above)."""
    out = Path(out)
    arrays = {(v, w): np.load(out / f"{VISITS[v]}_{w}.npy", mmap_mode="r") for v in range(2) for w in VIEWS}
    done, n = np.load(out / "done.npy"), len(arrays[0, "t1"])
    failures = []
    if not done.all():
        failures.append(f"{int((~done).sum())} scans not prepared")
    if not all(np.isfinite(a[i]).all() for a in arrays.values() for i in range(n)):
        failures.append("a scan holds a value that is not finite")
    own, keep, summary = np.zeros((n, 2), np.float32), np.ones(n, bool), {}
    for k, view in enumerate(VIEWS):
        both = at_4mm(arrays[0, view]) @ at_4mm(arrays[1, view]).T
        own[:, k] = np.diag(both)
        level = float(np.percentile(both[~np.eye(n, dtype=bool)], KEEP_ABOVE))
        keep &= own[:, k] > level
        summary[view] = {"a person's two visits, correlation (5%, median)": np.percentile(own[:, k], [5, 50]).round(3).tolist(),
                         "two people, 99%": round(level, 3), "people at or below it": int((own[:, k] <= level).sum())}
    np.save(out / "alignment.npy", own)
    np.save(out / "keep.npy", keep)
    summary["people kept"] = f"{int(keep.sum())} of {n}"
    if 1 - keep.mean() > MOST_DROPPED:
        failures.append(f"the visits of {1 - keep.mean():.0%} of the people do not line up")
    dice = []
    for v in range(2):
        for i in range(n):
            a, b = arrays[v, "t1"][i] != 0, arrays[v, "flair"][i] != 0
            dice.append(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
    summary["T1 and FLAIR brain overlap in a visit (Dice)"] = {"median": round(float(np.median(dice)), 3),
                                                               "lowest": round(float(np.min(dice)), 3)}
    if min(dice) < OVERLAP:
        failures.append(f"a visit's T1 and FLAIR brains overlap at only {min(dice):.3f}")
    summary["brain cut off by the box, largest (mL)"] = round(float(np.load(out / "cut_ml.npy").max()), 2)
    print(json.dumps(summary, indent=1))
    print("CHECK", "passes" if not failures else "FAILS: " + "; ".join(failures), flush=True)
    return not failures


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="what", required=True)
    s.add_parser("list")
    b = s.add_parser("build")
    b.add_argument("out")
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--limit", type=int, default=None)
    c = s.add_parser("check")
    c.add_argument("out")
    a = p.parse_args()
    if a.what == "list":
        _, counts = people()
        print(json.dumps(counts, indent=1))
        return 0
    if a.what == "build":
        build(a.out, a.workers, a.limit)
        return 0
    return 0 if check(a.out) else 1


if __name__ == "__main__":
    sys.exit(main())
