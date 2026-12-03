"""Stage 115, feasibility only (no codes, no biomarker values read beyond their dates): how many of the bank's main
subjects have a UPenn plasma draw near their T1. Standard library only, for the cluster's login node. Prints counts.

Main subjects as stage 105 and 112: kept in the bank's manifest, the anchor table's row names the same two scans, and
T1 and FLAIR at most 30 days apart. For each, the plasma draw nearest the T1's date.

    python3 overlap.py ANCHORS_CSV MANIFEST_CSV PLASMA_CSV
"""

import csv
import re
import sys
from collections import Counter
from datetime import date

SAME_VISIT = 30
WINDOWS = (90, 180, 365, 730)


def parse(s):
    s = (s or "").strip()
    if not s:
        return None
    if "-" in s:
        y, m, d = s[:10].split("-")
        return date(int(y), int(m), int(d))
    m, d, y = s.split("/")
    return date(int(y), int(m), int(d))


def scan(name):  # adni_anchors.scan_name
    return re.sub(r"(_brain_stripped|_brain)?\.nii\.gz$", ".nii.gz", name)


def main(anchors, manifest, plasma):
    draws = {}
    with open(plasma, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = parse(r["EXAMDATE"])
            if d is not None:
                draws.setdefault(r["PTID"], []).append((d, r["PHASE"]))
    table = {}
    with open(anchors, newline="") as f:
        for r in csv.DictReader(f):
            table[r["subject"]] = r
    split, nearest, phase = {}, {}, {}
    with open(manifest, newline="") as f:
        for m in csv.DictReader(f):
            if str(m.get("excluded", "0")) not in ("0", ""):
                continue
            row = table.get(m["subject"])
            if row is None or (scan(row["t1_file"]), scan(row["flair_file"])) != (scan(m["t1_file"]),
                                                                                    scan(m["flair_file"])):
                continue
            if row["pair_gap_days"] == "" or int(float(row["pair_gap_days"])) > SAME_VISIT:
                continue
            t1 = parse(row["t1_date"])
            if t1 is None:
                continue
            split[m["subject"]] = m["split"]
            gaps = sorted((abs((d - t1).days), p) for d, p in draws.get(m["subject"], []))
            nearest[m["subject"]] = gaps[0][0] if gaps else None
            phase[m["subject"]] = gaps[0][1] if gaps else None
    splits = sorted(set(split.values()))
    print(f"plasma table: {sum(len(v) for v in draws.values())} draws, {len(draws)} subjects")
    print(f"main subjects (kept, same scans, T1 and FLAIR within {SAME_VISIT} days): {len(split)} "
          f"({', '.join(f'{s} {sum(1 for v in split.values() if v == s)}' for s in splits)})")
    print(f"  with any plasma draw: {sum(1 for v in nearest.values() if v is not None)}")
    for w in WINDOWS:
        ok = [s for s, g in nearest.items() if g is not None and g <= w]
        by = Counter(split[s] for s in ok)
        print(f"  nearest draw within {w:3d} days of the T1: {len(ok)} "
              f"({', '.join(f'{s} {by.get(s, 0)}' for s in splits)}); "
              f"phases {dict(Counter(phase[s] for s in ok).most_common())}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
