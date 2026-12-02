"""Stage 107 R3 on ADNI (rules in HANDOFF.md section 6, written 2 Dec 2026 about 09:15; banks read about 10:05): TwoNN,
the one estimator trusted on the banks, on stage 90's eleven ADNI codes, with Levina-Bickel and the noise checks
described. Standard library only, for the cluster's login node (no numpy there; the user chose this route 2 Dec).

    python3 adni_purepy.py EXPORTS_DIR MANIFEST ANCHORS OUT.json

Subjects as stage 106: kept bank subjects whose row in stage 105's table names the same two scans and whose views
were acquired within 30 days. Fitting: those in the training split (each view's code is standardized on them);
reading: validation and test. m is the two views' mean per subject over fitting and reading subjects together, e half
their difference. Writes aggregates only (readings, counts); nothing per subject is written or printed.
"""

import ast
import csv
import json
import math
import random
import re
import statistics
import struct
import sys
import zipfile
from array import array
from heapq import nsmallest
from pathlib import Path

CODES = {  # label -> stage 90 export under adni/stage90 (as stage 106)
    **{f"c16_s{s}": f"c2/exports/adni_codebatch_predict1_c16_20k_s{s}.npz" for s in (42, 1, 2)},
    **{f"c20_s{s}": f"c/exports/adni_codebatch_predict1_c20_20k_s{s}.npz" for s in (42, 1, 2)},
    "u24_s42": "exports/adni_predict1_c24_20k.npz",
    "u24_s1": "exports/adni_predict1_c24_20k_s1.npz",
    **{f"c32_s{s}": f"c3/exports/adni_codebatch_predict1_c32_20k_s{s}.npz" for s in (42, 1, 2)},
}
SAME_VISIT = 30
LB_NEIGHBOURS = range(10, 21)
FRACTIONS, REPEATS = (1.0, 0.5, 0.25, 0.125), 8


def read_npy(f):
    if f.read(6) != b"\x93NUMPY":
        raise ValueError("not an .npy member")
    major = f.read(2)[0]
    length = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
    header = ast.literal_eval(f.read(length).decode("latin1"))
    if header["fortran_order"]:
        raise ValueError("Fortran order is not handled")
    descr, shape, data = header["descr"], tuple(header["shape"]), f.read()
    if descr in ("<f4", "<f8"):
        values = array("f" if descr == "<f4" else "d")
        if values.itemsize != int(descr[2]) or sys.byteorder != "little":
            raise ValueError("unexpected float layout")
        values.frombytes(data)
        return values, shape
    if descr.startswith("<U"):
        width = int(descr[2:])
        count = math.prod(shape) if shape else 1
        return [data[i * 4 * width : (i + 1) * 4 * width].decode("utf-32-le").rstrip("\x00") for i in range(count)], shape
    raise ValueError(f"dtype {descr} is not handled")


def read_npz(path, keys):
    out = {}
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        for key in keys:
            if key + ".npy" in names:
                with z.open(key + ".npy") as f:
                    out[key] = read_npy(f)
    return out


def scan_name(file_name):  # adni_anchors.scan_name on the file's own name
    return re.sub(r"(_brain_stripped|_brain)?\.nii\.gz$", ".nii.gz", Path(file_name).name)


def same_visit_subjects(manifest, anchors):
    """The kept manifest subjects whose table row names the same two scans and whose views are within 30 days."""
    with open(anchors, newline="") as f:
        table = {r["subject"]: r for r in csv.DictReader(f)}
    keep = set()
    with open(manifest, newline="") as f:
        for m in csv.DictReader(f):
            if str(m.get("excluded", "0")) not in ("0", ""):
                continue
            t = table.get(m["subject"])
            if t is None or (scan_name(t["t1_file"]), scan_name(t["flair_file"])) != (
                scan_name(m["t1_file"]),
                scan_name(m["flair_file"]),
            ):
                continue
            gap = (t.get("pair_gap_days") or "").strip()
            if gap and float(gap) <= SAME_VISIT:
                keep.add(m["subject"])
    return keep


def rows_of(values, shape):
    """(2, n, d) float array -> [view][subject] lists of d floats."""
    views, n, d = shape
    return [[list(values[(v * n + i) * d : (v * n + i + 1) * d]) for i in range(n)] for v in range(views)]


def standardized_m_e(fit, read):
    """fit, read: [view][subject][unit]. Standardize each view on its fitting rows (population sd), then the two
    views' mean m and half-difference e over fitting and reading rows together."""
    d = len(fit[0][0])
    scaled = []
    for v in range(2):
        cols = list(zip(*fit[v]))
        mean = [sum(c) / len(c) for c in cols]
        sd = [math.sqrt(sum((x - mu) ** 2 for x in c) / len(c)) or 1.0 for c, mu in zip(cols, mean)]
        scaled.append([[(x[j] - mean[j]) / sd[j] for j in range(d)] for x in fit[v] + read[v]])
    m = [[(a + b) / 2 for a, b in zip(x, y)] for x, y in zip(scaled[0], scaled[1])]
    e = [[(a - b) / 2 for a, b in zip(x, y)] for x, y in zip(scaled[0], scaled[1])]
    return m, e


def distances(points):
    """Full Euclidean distance matrix as one flat array('d') (n * n)."""
    n = len(points)
    out = array("d", bytes(8 * n * n))
    for i in range(n):
        p = points[i]
        for j in range(i + 1, n):
            q = points[j]
            dist = math.sqrt(sum((a - b) * (a - b) for a, b in zip(p, q)))
            out[i * n + j] = dist
            out[j * n + i] = dist
    return out


def neighbours(dist, n, rows, k):
    """For each row in ``rows``: its k smallest distances to the other rows in ``rows``."""
    return [nsmallest(k, (max(dist[i * n + j], 1e-12) for j in rows if j != i)) for i in rows]


def twonn(dist, n, rows):
    near = neighbours(dist, n, rows, 2)
    return (len(rows) - 1) / sum(math.log(r[1] / r[0]) for r in near)


def levina_bickel(dist, n, rows):
    near = neighbours(dist, n, rows, max(LB_NEIGHBOURS))
    estimates = []
    for k in LB_NEIGHBOURS:
        total = sum(math.log(r[k - 1] / r[j]) for r in near for j in range(k - 1))
        estimates.append(1.0 / (total / (len(near) * (k - 1))))
    return sum(estimates) / len(estimates)


def trace_cov(points):
    cols = list(zip(*points))
    return sum(statistics.variance(c) for c in cols)


def estimate(m, e, seed=0):
    n = len(m)
    dist = distances(m)
    everyone = list(range(n))
    out = {"twonn": twonn(dist, n, everyone), "levina_bickel": levina_bickel(dist, n, everyone),
           "noise_ratio": trace_cov(e) / trace_cov(m), "subjects": n}
    rng = random.Random(seed)
    for f in FRACTIONS:
        if f == 1.0:
            out["twonn_1.0"] = out["twonn"]
            continue
        size = int(round(f * n))
        out[f"twonn_{f}"] = sum(twonn(dist, n, rng.sample(everyone, size)) for _ in range(REPEATS)) / REPEATS
    return out


def code(path, keep):
    keys = [f"{a}_{s}" for a in ("code", "ids") for s in ("train", "val", "test")]
    d = read_npz(path, keys)
    fit, read = [[], []], [[], []]
    counts = {"export": 0, "fit": 0, "read": 0}
    for split in ("train", "val", "test"):
        if f"code_{split}" not in d:
            continue
        values, shape = d[f"code_{split}"]
        ids, _ = d[f"ids_{split}"]
        if shape[1] != len(ids):
            raise SystemExit(f"{Path(path).name}: {shape[1]} codes for {len(ids)} IDs")
        rows = rows_of(values, shape)
        counts["export"] += len(ids)
        for i, sid in enumerate(ids):
            if sid in keep:
                target = fit if split == "train" else read
                for v in range(2):
                    target[v].append(rows[v][i])
                counts["fit" if split == "train" else "read"] += 1
    m, e = standardized_m_e(fit, read)
    return {"units": shape[2], "counts": counts, **estimate(m, e)}


def width_of(label):
    return int(re.match(r"^[a-z]+(\d+)_", label).group(1))


def r3(report):
    by = {}
    for label, row in report.items():
        by.setdefault(width_of(label), []).append(row["twonn"])
    med = {w: statistics.median(v) for w, v in sorted(by.items())}
    if sorted(med) != [16, 20, 24, 32]:
        return {"verdict": "incomplete", "medians": med}
    span = max(med.values()) - min(med.values())
    verdict = "stable" if span <= 2 else "climbs" if med[32] - med[16] >= 4 else "unresolved"
    out = {"verdict": verdict, "medians": med, "span": span}
    if verdict == "stable":
        out["width"] = statistics.median([row["twonn"] for row in report.values()])
    return out


def summary(report, rule):
    lines = ["Stage 107 R3: TwoNN on ADNI's codes (same-visit subjects; fitting = training split)", "",
             f"R3 {rule['verdict']}: TwoNN medians at 16 / 20 / 24 / 32 units "
             + " / ".join(f"{rule['medians'].get(w, float('nan')):.2f}" for w in (16, 20, 24, 32))
             + (f"; span {rule['span']:.2f}" if "span" in rule else "")
             + (f"; width {rule['width']:.2f}" if "width" in rule else ""), "",
             "per code: TwoNN (all; a half / a quarter / an eighth of the subjects, mean of 8 draws) | Levina-Bickel | "
             "noise ratio (trace of e's covariance over m's) | fit / read subjects"]
    for label, row in report.items():
        lines.append(f"  {label:8s} {row['units']:2d} units: TwoNN {row['twonn']:.2f} ("
                     + " / ".join(f"{row[f'twonn_{f}']:.2f}" for f in FRACTIONS[1:])
                     + f") | LB {row['levina_bickel']:.2f} | noise {row['noise_ratio']:.3f} | "
                     f"{row['counts']['fit']} / {row['counts']['read']}")
    return "\n".join(lines) + "\n"


def main():
    exports, manifest, anchors, out = (Path(a) for a in sys.argv[1:5])
    keep = same_visit_subjects(manifest, anchors)
    print(f"same-visit subjects with the same two scans: {len(keep)}", flush=True)
    report = {}
    for label, rel in CODES.items():
        report[label] = code(exports / rel, keep)
        r = report[label]
        print(f"{label}: TwoNN {r['twonn']:.2f}, Levina-Bickel {r['levina_bickel']:.2f}, noise {r['noise_ratio']:.3f}",
              flush=True)
    rule = r3(report)
    out.write_text(json.dumps({"R3": rule, "codes": report}, indent=1) + "\n")
    text = summary(report, rule)
    out.with_name("summary.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
