"""Summarize Stage 150's 2 mm TwoNN estimates against matched 3 mm codes.

The optional synthetic calibration reuses Stage 108's bank-like generator at each measured code width and the
resolution/width group's observed median view-disagreement ratio. It writes only synthetic curves and aggregate
estimates; no subject-level data is read here.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BURDEN = HERE.parents[1]
WIDTHS = (16, 32, 64, 128, 512, 1024)
MATCHED_WIDTHS = (16, 32, 64, 128, 512)
SEEDS = ("42", "1", "2")
ALL_DIMS = (7, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40)


def reference_codes():
    causal = BURDEN / "causal"
    sources = {
        16: (causal / "stage107/adni/r3.json", "codes"),
        32: (causal / "stage107/adni/r3.json", "codes"),
        64: (causal / "stage109/twonn_c64.json", None),
        128: (causal / "stage113/twonn_c128.json", None),
        512: (causal / "stage127/twonn_c512.json", None),
    }
    rows = {}
    for units, (path, group) in sources.items():
        report = json.loads(path.read_text())
        data = report[group] if group else report
        rows[units] = {}
        for seed in SEEDS:
            key = f"c{units}_s{seed}"
            if key not in data:
                raise ValueError(f"missing 3 mm reference {key} in {path}")
            row = data[key]
            if int(row.get("units", -1)) != units or not isinstance(row.get("twonn"), (int, float)):
                raise ValueError(f"invalid 3 mm reference row {key}")
            rows[units][seed] = row
    return rows


def check_references():
    rows = reference_codes()
    if tuple(sorted(rows)) != MATCHED_WIDTHS:
        raise ValueError(f"unexpected matched-width set: {tuple(sorted(rows))}")
    print("3 mm references available at widths 16, 32, 64, 128 and 512; seeds 42, 1, 2")
    print("No 3 mm reference exists at 1024 units; that width is a 2 mm-only extension.")


def load_2mm(directory):
    rows = {}
    for units in WIDTHS:
        rows[units] = {}
        for seed in SEEDS:
            path = Path(directory) / f"2mm_c{units}_s{seed}.json"
            if not path.exists():
                continue
            report = json.loads(path.read_text())
            key = f"2mm_c{units}_s{seed}"
            if key not in report:
                raise ValueError(f"missing {key} in {path}")
            row = report[key]
            if int(row.get("units", -1)) != units:
                raise ValueError(f"{path} says {row.get('units')} units, expected {units}")
            rows[units][seed] = row
    return rows


def matched_deltas(two_mm, three_mm):
    return [float(two_mm[seed]["twonn"]) - float(three_mm[seed]["twonn"]) for seed in SEEDS]


def resolution_verdict(deltas):
    if len(deltas) != 3 or any(delta is None for delta in deltas):
        return "incomplete"
    median = statistics.median(deltas)
    if median >= 1.5 and all(delta > 0 for delta in deltas):
        return "higher at 2 mm"
    if median <= -1.5 and all(delta < 0 for delta in deltas):
        return "lower at 2 mm"
    if abs(median) <= 0.5 and all(abs(delta) <= 1.5 for delta in deltas):
        return "no material shift by rule"
    return "unresolved"


def interpolate_dimension(dimensions, curve, reading):
    for index, value in enumerate(curve):
        if value >= reading:
            if index == 0:
                return float(dimensions[0]) if value == reading else None
            x0, x1 = dimensions[index - 1], dimensions[index]
            y0, y1 = curve[index - 1], value
            if y1 == y0:
                return float(x1)
            return float(x0 + (reading - y0) * (x1 - x0) / (y1 - y0))
    return None


def calibration_readable(dimensions, curves):
    if 16 not in dimensions or 20 not in dimensions or not curves:
        return False
    low, high = dimensions.index(16), dimensions.index(20)
    return all(curve[high] - curve[low] >= 1.5 for curve in curves.values())


def calibrate_group(units, rows, resolution, draws=10):
    if len(rows) < 2:
        return None
    import numpy as np

    sys.path.insert(0, str(HERE.parent / "stage113"))
    import calibration as stage113_calibration

    twonn = stage113_calibration.T
    dimensions = tuple(dimension for dimension in ALL_DIMS if dimension <= units)
    if len(dimensions) < 2:
        return None
    twonn.DIMS = dimensions
    noise = statistics.median(float(row["noise_ratio"]) for row in rows.values())
    conditions = list(dict.fromkeys(
        (law, sigma) for law, sigma, _ in stage113_calibration.bank_like()
    ))
    curves = {}
    for condition_index, (law, sigma) in enumerate(conditions):
        curve = []
        for dimension_index, dimension in enumerate(dimensions):
            estimates = []
            for draw in range(draws):
                rng = np.random.default_rng(
                    [150, 2 if resolution == "2mm" else 3, units, condition_index, dimension_index, draw]
                )
                synthetic = twonn.codes(
                    twonn.N, [twonn.SD] * dimension, units, law, sigma, noise, rng
                )
                estimates.append(twonn.measure(synthetic, twonn.N_FIT, subsets=False)["twonn"])
            curve.append(statistics.mean(estimates))
        curves[f"{law}|{sigma}"] = curve

    estimates_by_seed = {}
    for seed, row in rows.items():
        inverses = [
            interpolate_dimension(dimensions, curve, float(row["twonn"]))
            for curve in curves.values()
        ]
        estimates_by_seed[seed] = (
            statistics.median(inverses) if all(value is not None for value in inverses) else None
        )
    return {
        "width": units,
        "resolution": resolution,
        "input_noise_ratio": noise,
        "conditions": [[law, sigma] for law, sigma in conditions],
        "dimensions": list(dimensions),
        "curves": curves,
        "estimated_dimensions": estimates_by_seed,
        "readable": calibration_readable(dimensions, curves),
    }


def calibrate(two_mm, three_mm, draws=10):
    result = {}
    for resolution, collection in (("2mm", two_mm), ("3mm", three_mm)):
        for units, rows in collection.items():
            if len(rows) >= 2:
                result[f"{resolution}_c{units}"] = calibrate_group(units, rows, resolution, draws)
    return result


def format_estimate(value):
    return "outside calibration range" if value is None else f"{value:.2f}"


def summarize(directory, do_calibrate=False, draws=10, summary=None):
    two_mm = load_2mm(directory)
    three_mm = reference_codes()
    calibration = calibrate(two_mm, three_mm, draws) if do_calibrate else {}
    lines = [
        "Stage 150: 2 mm TwoNN dimensionality by code width",
        "TwoNN is computed on the mean of the standardized T1 and FLAIR codes, using the same 1,412 same-visit subjects.",
        "Matched 3 mm results are existing reports; 1024 units has no 3 mm comparator.",
        "",
        "width | 2 mm TwoNN | 3 mm TwoNN | raw paired deltas | calibrated paired deltas | verdict | calibrated dimensions (2 mm / 3 mm)",
    ]
    for units in WIDTHS:
        two_rows = two_mm[units]
        two_values = [float(two_rows[s]["twonn"]) for s in SEEDS if s in two_rows]
        two_text = " / ".join(f"{float(two_rows[s]['twonn']):.2f}" if s in two_rows else "-" for s in SEEDS)
        if units in three_mm:
            three_rows = three_mm[units]
            three_text = " / ".join(f"{float(three_rows[s]['twonn']):.2f}" for s in SEEDS)
            raw_deltas = matched_deltas(two_rows, three_rows) if len(two_rows) == 3 else []
            raw_delta_text = " / ".join(f"{delta:+.2f}" for delta in raw_deltas) if raw_deltas else "-"
            if do_calibrate:
                two_dim = calibration.get(f"2mm_c{units}", {}).get("estimated_dimensions", {})
                three_dim = calibration.get(f"3mm_c{units}", {}).get("estimated_dimensions", {})
                cal_deltas = [
                    two_dim.get(seed) - three_dim.get(seed)
                    if two_dim.get(seed) is not None and three_dim.get(seed) is not None else None
                    for seed in SEEDS
                ]
                cal_delta_text = " / ".join(
                    "-" if value is None else f"{value:+.2f}" for value in cal_deltas
                )
                verdict = resolution_verdict(cal_deltas)
                cal_text = " / ".join(
                    f"{format_estimate(two_dim.get(s))} / {format_estimate(three_dim.get(s))}" for s in SEEDS
                )
            else:
                cal_delta_text, verdict, cal_text = "not run", "not calibrated", "not run"
        else:
            three_text, raw_delta_text, cal_delta_text, verdict = "—", "—", "—", "no matched comparator"
            if do_calibrate:
                two_dim = calibration.get(f"2mm_c{units}", {}).get("estimated_dimensions", {})
                cal_text = " / ".join(format_estimate(two_dim.get(s)) for s in SEEDS)
            else:
                cal_text = "not run"
        lines.append(
            f"{units:4d} | {two_text} | {three_text} | {raw_delta_text} | {cal_delta_text} | {verdict} | {cal_text}"
        )
        if len(two_values) < 2:
            lines.append(f"     INCOMPLETE: only {len(two_values)} of 3 2 mm runs scored at {units} units.")

    if 1024 in two_mm and 512 in two_mm and len(two_mm[1024]) == 3 and len(two_mm[512]) == 3:
        if do_calibrate:
            estimates_1024 = calibration["2mm_c1024"]["estimated_dimensions"]
            estimates_512 = calibration["2mm_c512"]["estimated_dimensions"]
            delta = [
                estimates_1024[s] - estimates_512[s]
                if estimates_1024[s] is not None and estimates_512[s] is not None else None
                for s in SEEDS
            ]
            readable = calibration["2mm_c1024"]["readable"]
            if not readable or any(value is None for value in delta):
                verdict = "calibration cannot resolve growth"
            else:
                median = statistics.median(delta)
                if abs(median) <= 1.5:
                    verdict = "levels off"
                elif median >= 3.0:
                    verdict = "keeps growing"
                else:
                    verdict = "unresolved"
            lines += [
                "",
                f"2 mm 512 -> 1024 calibrated-width differences by seed: "
                f"{', '.join('-' if value is None else f'{value:+.2f}' for value in delta)}; "
                f"median {'-' if any(value is None for value in delta) else f'{statistics.median(delta):+.2f}'}; "
                f"{verdict}.",
            ]
        else:
            lines += [
                "",
                "The 2 mm 512-to-1024 dimensionality comparison requires the optional synthetic calibration.",
            ]
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    if do_calibrate:
        Path(directory, "calibration_s150.json").write_text(json.dumps(calibration, indent=1) + "\n")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=HERE / "out")
    parser.add_argument("--check-references", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.check_references:
        check_references()
        return
    if args.draws < 1:
        parser.error("--draws must be positive")
    summarize(args.directory, args.calibrate, args.draws, args.summary)


if __name__ == "__main__":
    main()
