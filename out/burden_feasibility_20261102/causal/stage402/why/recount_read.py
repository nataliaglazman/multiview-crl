"""Recount of the readings from the per-measure group scores, without NumPy.  python recount_read.py SEED"""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def halves():
    with (HERE.parent / "size_reading.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = defaultdict(list)
    for name in {x["family"] for x in rows}:
        group = [x for x in rows if x["family"] == name]
        mid = statistics.median(float(x["mm3"]) for x in group)
        for x in group:
            out[name, int(float(x["mm3"]) > mid)].append(x["code"])
    assert len(out) == 8 and sum(map(len, out.values())) == 253
    return out


def check(folder, name, bins):
    report = json.loads((folder / name).read_text())
    data = {}
    with (folder / "by_measure.csv").open() as f:
        for x in csv.DictReader(f):
            data[x["table"], x["code" if "code" in x else "features"], x["features"], x["scan"]] = float(x["r2"])
    worst, count, points = 0.0, 0, {}
    for table in ("whole", "own"):
        for features, saved in report[table]["r2"].items():
            for side in (0, 1):
                got = statistics.mean(statistics.mean(data[table, m, features, v] for v in ("T1", "FLAIR") for m in ids) for (_, s), ids in bins.items() if s == side)
                points[table, features, side] = got
                worst, count = max(worst, abs(got - saved[side])), count + 1
    return report, points, count, worst


def main():
    seed, bins = int(sys.argv[1]), halves()
    report, p, count, worst = check(HERE / f"s{seed}", "read.json", bins)
    steps = sorted((k for k in report["whole"]["when"]), key=int)
    last = steps[-1]
    for table in ("whole", "own"):
        for side, size in enumerate(("small", "large")):
            gap = {t: p[table, f"local_{t}", side] - p[table, f"plain_{t}", side] for t in steps}
            pairs = [(gap[t] / gap[last], report[table]["when"][t][side]) for t in steps]
            pairs.append(((p[table, f"last_local_{last}", side] - p[table, f"last_plain_{last}", side]) / gap[last], report[table]["where"][side]))
            pairs += [(p[table, a, side] - p[table, b, side], v[size][0]) for k, v in report[table]["gaps"].items() for a, b in [k.split(" - ")] if (table, a, side) in p and (table, b, side) in p]
            worst, count = max(worst, *(abs(x - y) for x, y in pairs)), count + len(pairs)
    print(f"read.json: {count} numbers, largest difference {worst:.1e}")
    folder = HERE / f"aligned_s{seed}"
    if (folder / "aligned.json").exists():
        report, p, count, worst = check(folder, "aligned.json", bins)
        for table in ("whole", "own"):
            for side, size in enumerate(("small", "large")):
                ref = p[table, "stack of plain and plain_other", side]
                pairs = [(p[table, k, side] - ref, v[size][0]) for k, v in report[table]["over_second_plain"].items()]
                worst, count = max(worst, *(abs(x - y) for x, y in pairs)), count + len(pairs)
        print(f"aligned.json: {count} numbers, largest difference {worst:.1e}")


if __name__ == "__main__":
    main()
