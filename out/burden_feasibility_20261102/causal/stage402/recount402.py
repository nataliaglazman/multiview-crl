"""Independently recompute every point comparison from the group scores, without NumPy."""

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def recount(root, sizes):
    report = json.loads((root / "result.json").read_text())
    with sizes.open() as f:
        rows = list(csv.DictReader(f))
    bins = defaultdict(list)
    for name in {x["family"] for x in rows}:
        group = [x for x in rows if x["family"] == name]
        mid = statistics.median(float(x["mm3"]) for x in group)
        for x in group:
            bins[(name, int(float(x["mm3"]) > mid))].append(x["code"])
    assert len(bins) == 8 and sum(map(len, bins.values())) == 253
    with (root / "by_measure.csv").open() as f:
        data = {(x["table"], x["method"], x["seed"], x["scan"], x["code"]): float(x["r2"]) for x in csv.DictReader(f)}
    assert len(data) == 253 * 3 * 3 * 2 * 2
    errors = []
    for table in ("whole", "own"):
        section = report[table]
        for size, key in enumerate(("small", "large")):
            points = {}
            for model in ("detail", "plain", "auto"):
                runs = []
                for i, seed in enumerate(("42", "1", "2")):
                    groups = [
                        statistics.mean(data[table, model, seed, v, x] for v in ("T1", "FLAIR") for x in ids)
                        for (name, side), ids in bins.items()
                        if side == size
                    ]
                    runs.append(statistics.mean(groups))
                    errors.append(abs(runs[-1] - section["by_seed"][model][i][size]))
                points[model] = statistics.median(runs)
                errors.append(abs(points[model] - section["means"][model][size]))
            for pair, comp in section["comparisons"].items():
                first, second = pair.split("-")
                errors.append(abs(points[first] - points[second] - comp[key][0]))
    if not all(math.isfinite(x) and x < 1e-10 for x in errors):
        raise ValueError("recount mismatch")
    return f"{len(errors)} point checks, maximum difference {max(errors):.3g}"


if __name__ == "__main__":
    print(recount(Path(sys.argv[1]), Path(__file__).with_name("size_reading.csv")))
