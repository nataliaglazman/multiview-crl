"""Stage 327 (rules: causal/stage327/NOTES.md): which FreeSurfer measures change over the years, and which last?

From FreeSurfer's repeated scans alone (UCSFFSX7, every person with two or more scans); no code, scan or model of ours is read.
Each measure is taken as the anatomy reader takes it (log(1 + x), thickness as measured, adjusted for log ICV by one line, in
units of the spread between people; a person's own ICVs are averaged, so ICV's error is not change). Between two scans g years
apart, the mean squared difference is noise plus real change: E d^2 = 2 noise^2 + (yearly change)^2 g^2. A straight line in g^2
separates the two. "Does not last" = (yearly change)^2 G / 2, with G the mean squared gap of stage 319's training pairs: the
share of a measure's spread between people that the two visits of a far pair do not share.

  python rates327.py FREESURFER.csv PEOPLE.csv READABLE.json OUT.csv
READABLE.json is stage 314's result.json (its set "average" names the 192 measures stage 319 read). OUT.csv: one row a
measure, no person in it, with its group: changing, middle or lasting (thirds of the readable ones).
"""
import csv
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage187"), str(HERE.parents[1])]
import adni_anchors as AA  # noqa: E402
import shared_measures as SM  # noqa: E402

LONGEST, ROBUST = 8.0, 5.0  # pairs up to 8 years apart; differences beyond 5 robust SDs of their gap's bin are cut to that


def values(row, cols):
    """(measures as the reader takes them before ICV, log ICV) of one FreeSurfer row, or None."""
    if SM.failed(row, ("OVERALLQC",)):
        return None
    icv = SM.positive(row.get(SM.ICV))
    if math.isnan(icv):
        return None
    passed = {f: not SM.failed(row, SM.LOBE_QC if f in SM.CORTICAL else SM.SUBCORTICAL_QC) for f in SM.FAMILIES}
    x = np.array([SM.positive(row.get(c)) if passed[f] else math.nan for c, f in cols])
    return np.where([f == "TA" for _, f in cols], x, np.log1p(x)), math.log(icv)


def main():
    table, people, readable, out = sys.argv[1:]
    _, by_subject, columns = AA.freesurfer_rows(table)
    cols = [c for c in SM.measure_columns(columns)]
    names = [c for c, _ in cols]
    wanted = json.loads(Path(readable).read_text())["sets"]["average"]
    with open(people, newline="") as f:
        gaps = np.array([abs(float(r["gap_years"])) for r in csv.DictReader(f)])
    mean_square_gap = float((gaps**2).mean())
    latest, pairs = [], []
    for rows in by_subject.values():
        seen = [(date.fromisoformat(r["EXAMDATE"][:10]), values(r, cols)) for r in sorted(rows, key=lambda r: r["EXAMDATE"])]
        seen = [(d, v) for d, v in seen if v is not None]
        if not seen:
            continue
        latest.append(seen[-1][1])
        for i in range(len(seen)):
            for j in range(i + 1, len(seen)):
                g = (seen[j][0] - seen[i][0]).days / 365.25
                if g <= LONGEST:
                    pairs.append((g, seen[j][1][0] - seen[i][1][0], 1 / (len(seen) - 1)))  # each person weighs by their scans
    y, icv = np.stack([v for v, _ in latest]), np.array([i for _, i in latest])
    sd = np.full(len(cols), np.nan)
    for k in range(len(cols)):
        ok = np.isfinite(y[:, k])
        if ok.sum() > 100:
            sd[k] = (y[ok, k] - np.polyval(np.polyfit(icv[ok], y[ok, k], 1), icv[ok])).std()
    gap, weight = np.array([p[0] for p in pairs]), np.array([p[2] for p in pairs])
    d = np.stack([p[1] for p in pairs]) / sd
    bins = np.digitize(gap, (0.25, 0.75, 1.5, 2.5, 3.5, 5, 6.5))
    for b in np.unique(bins):
        at = bins == b
        middle = np.nanmedian(d[at], 0)
        spread = 1.4826 * np.nanmedian(np.abs(d[at] - middle), 0)
        d[at] = np.clip(d[at], middle - ROBUST * spread, middle + ROBUST * spread)
    rows = []
    for k, (code, family) in enumerate(cols):
        ok = np.isfinite(d[:, k])
        if code not in wanted or not ok.any():
            continue
        x, z, w = np.c_[np.ones(ok.sum()), gap[ok] ** 2], d[ok, k] ** 2, weight[ok]
        noise, real = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (z * w))
        slope = (w * gap[ok] * d[ok, k]).sum() / (w * gap[ok] ** 2).sum()
        rows.append({"measure": code, "family": family, "pairs": int(ok.sum()), "does_not_last": real * mean_square_gap / 2,
                     "noise": noise / 2, "mean_change_a_year": slope})
    if {r["measure"] for r in rows} != set(wanted):
        raise SystemExit("REFUSED: a readable measure has no repeated scans")
    rows.sort(key=lambda r: -r["does_not_last"])
    third = len(rows) // 3
    for i, r in enumerate(rows):
        r["group"] = "changing" if i < third else "lasting" if i >= len(rows) - third else "middle"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(f"{len(latest)} people, {len(pairs)} pairs of scans; mean squared gap of stage 319's pairs {mean_square_gap:.2f} years^2")


if __name__ == "__main__":
    main()
