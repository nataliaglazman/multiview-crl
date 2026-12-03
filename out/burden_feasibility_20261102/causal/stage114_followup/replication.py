"""Read the five fresh Stage 114 pairs using the original calibration and Rule X."""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage114"))
import calibration_256 as original

SEEDS = (201, 202, 203, 204, 205)
WIDTHS = (original.BASE, original.WIDE)


def summarize(calibration, reports):
    curves = original.curves(calibration)
    dims = original.V.DIMS
    readable = all(
        per[original.WIDE][dims.index(20)] - per[original.WIDE][dims.index(16)] >= original.SEES
        for per in curves.values()
    )
    counts = {"export": 1552, "fit": 1016, "read": 396}
    raw, calibrated = {}, {}
    for width in WIDTHS:
        readings = []
        for seed in SEEDS:
            label = f"c{width}_s{seed}"
            row = reports[label]
            if row["units"] != width or row["subjects"] != 1412 or row["counts"] != counts:
                raise ValueError(f"{label}: expected Stage 114's width and cohort")
            value = row["twonn"]
            if not math.isfinite(value):
                raise ValueError(f"{label}: TwoNN must be finite")
            readings.append(value)
        raw[width] = np.asarray(readings)
        calibrated[width] = {value: original.V.calibrated(curves, width, value)[0] for value in readings}
        if any(value is None for value in calibrated[width].values()):
            raise ValueError(f"c{width}: a reading is outside the calibration range")

    base, wide = WIDTHS
    t_base, t_wide = (calibrated[width][np.median(raw[width])] for width in WIDTHS)
    print(f"Rule X: {original.rule_x(t_base, t_wide, readable, len(SEEDS))}")
    print(f"Calibrated width: {t_base:.2f} -> {t_wide:.2f} ({t_wide - t_base:+.2f})")
    for seed, a, b in zip(SEEDS, raw[base], raw[wide]):
        print(f"Seed {seed}: raw {a:.2f} -> {b:.2f}; calibrated change {calibrated[wide][b] - calibrated[base][a]:+.2f}")

    # Resample matched seed pairs and recalculate the primary statistic each time.
    draws = np.array(list(itertools.product(range(len(SEEDS)), repeat=len(SEEDS))))
    med_base, med_wide = (np.median(raw[width][draws], axis=1) for width in WIDTHS)
    changes = [calibrated[wide][b] - calibrated[base][a] for a, b in zip(med_base, med_wide)]
    if all(math.isfinite(change) for change in changes):
        lo, hi = np.percentile(changes, [2.5, 97.5])
        print(f"95% paired-seed bootstrap interval for the calibrated change: [{lo:+.2f}, {hi:+.2f}]")
    else:
        print("95% paired-seed bootstrap interval unavailable: some draws exceed the calibration range")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    reports = {}
    for path in args.reports:
        rows = json.loads(path.read_text())
        if reports.keys() & rows.keys():
            parser.error(f"{path}: duplicate width and seed")
        reports.update(rows)
    expected = {f"c{width}_s{seed}" for width in WIDTHS for seed in SEEDS}
    if reports.keys() != expected:
        parser.error(f"missing {sorted(expected - reports.keys())}; unexpected {sorted(reports.keys() - expected)}")
    summarize(json.loads((HERE.parent / "stage114" / "calibration.json").read_text()), reports)


if __name__ == "__main__":
    main()
