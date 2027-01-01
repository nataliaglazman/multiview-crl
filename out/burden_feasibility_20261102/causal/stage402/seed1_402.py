"""Early look at training seed 1 only, with score402's own functions. Descriptive: never gives a verdict.

score402 keeps room for three runs; with one, NumPy repeats it, so every median is seed 1's own value and the
intervals come from resampling people alone.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

import score402 as s

ROW = s.SEEDS.index(1)
s.SEEDS = (1,)
s.CHECKS = {k: (v[ROW],) for k, v in s.CHECKS.items()}


def reference_gap(adni, names, values):
    gaps = []
    for method, part in ((1, "R1e"), (2, "P1e")):
        for v, view in enumerate(s.VIEWS):
            old = {}
            for chunk in range(18):
                with np.load(adni / f"stage371/parts/bias_{part}_{view}_{chunk}.npz") as d:
                    for n, x in zip(d["names"].astype(str), 1 - d["unread"][:, 0].T):
                        old[n] = x[ROW]
            gaps.append(np.max(np.abs(values[method, 0, v, 0] - np.array([old[n] for n in names]))))
    return float(max(gaps))


def main(adni):
    out = adni / "stage402/interim_s1"
    out.mkdir(exist_ok=True)
    train = s.training_checks(adni)
    names, masks, scores, shuffled = s.measure(adni)
    raw, own = np.split(scores, 2, axis=-1)
    ref = reference_gap(adni, names, raw)
    control = np.mean([shuffled @ (m / m.sum(1, keepdims=True)).T for m in masks.values()], axis=(0, 1, 2))
    passed = bool(train[0]["passed"] and ref <= 0.001 and (control <= 0.02).all())
    report = dict(seed=1, verdict=None, training=train, ref_gap=ref, shuffle=control.tolist(), passed=passed)
    for key, values in (("whole", raw), ("own", own)):
        report[key] = s.summarize(values, masks, False)
        report[key].pop("by_seed")
        for c in report[key]["comparisons"].values():
            c.pop("seeds")
            c.pop("lead")
    with (out / "by_measure_s1.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "code", "method", "scan", "r2"])
        for key, values in (("whole", raw), ("own", own)):
            for i, m in enumerate(s.METHODS):
                for v, h in enumerate(s.VIEWS):
                    w.writerows((key, n, m, h, x) for n, x in zip(names, values[i, 0, v, 0]))
    (out / "seed1.json").write_text(json.dumps(report, allow_nan=False, indent=1))
    print("checks", passed, "reference gap", ref, "shuffle", control, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
