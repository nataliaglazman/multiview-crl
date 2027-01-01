"""Independently recompute point estimates from the two scan summaries. Write tidy CSVs."""
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

from design419 import design

ROOT = Path(__file__).resolve().parent
MODELS = {"P1t": "Whole brain autoencoder", "R1": "Whole brain contrastive",
          "Ap": "16 regions autoencoder", "F16": "16 regions contrastive"}
PAIRS = [("R1", "P1t"), ("F16", "Ap"), ("Ap", "P1t"), ("F16", "R1")]


def save(name, header, rows):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def check():
    d = json.loads((ROOT / "design.json").read_text())
    assert d == design()
    r = json.loads((ROOT / "result.json").read_text())
    assert (r["labelled"], r["held"], r["draws"]) == (982, 272, 1000)
    assert r["max_reference_error"] <= .002 and r["shuffled"] < .02
    groups = d["groups"]
    assert list(groups) == ["faint", "middle", "strong"]
    order = sum(groups.values(), [])
    values = r["r2_by_measure"]
    assert set(values) == set(d["models"])
    for scans in values.values():
        assert set(scans) == {"T1", "FLAIR"}
        assert all(len(a) == 192 and all(isfinite(z) and z <= 1 for z in a) for a in scans.values())
    av = {k: {name: (t + f) / 2 for name, t, f in zip(order, v["T1"], v["FLAIR"])} for k, v in values.items()}
    primary = {a: av[a + "_s42"] for a in MODELS}
    med = {a: {n: median(av[f"{a}_s{s}"][n] for s in [1, 2, 42]) for n in order} for a in MODELS if a != "Ap"}
    scores, gaps, per_measure, split = [], [], [], []
    for group, measures in {**groups, "all": order}.items():
        saved = r["groups"][group]
        for part, lookup in [("seed42", primary), ("median3", med)]:
            for a, data in lookup.items():
                m = mean(data[n] for n in measures)
                assert isclose(m, saved[part][a], abs_tol=1e-12)
                if part == "median3" and a in d["reference"]:
                    assert abs(m - d["reference"][a][group]) <= .002
        scores.append([group, len(measures), *[saved["seed42"][a] for a in MODELS]])
        for a, model in MODELS.items():
            scans = values[a + "_s42"]
            split.append([group, model, *[mean(scans[v][order.index(n)] for n in measures) for v in ("T1", "FLAIR")]])
        delta = {x + "-" + y: [primary[x][n] - primary[y][n] for n in measures] for x, y in PAIRS}
        delta["difference_in_gains"] = [w - b for w, b in zip(delta["F16-Ap"], delta["R1-P1t"])]
        for key, v in delta.items():
            stats = saved["gaps"][key]
            assert isclose(mean(v), stats["gap"], abs_tol=1e-12)
            assert sum(x > 0 for x in v) == stats["positive"] and stats["lo"] <= stats["hi"]
            label = "Contrastive regional gain minus autoencoder regional gain" if key == "difference_in_gains" else " minus ".join(MODELS[a] for a in key.split("-"))
            clear = (mean(v) >= .01 and stats["lo"] > 0) or (mean(v) <= -.01 and stats["hi"] < 0)
            gaps.append([group, label, mean(v), stats["lo"], stats["hi"], stats["positive"], len(v), clear])
        if group != "all":
            per_measure.extend([group, name, *[primary[m][name] for m in MODELS]] for name in measures)
    save("comparison.csv", ["Signal", "Measures", *MODELS.values()], scores)
    save("by_measure.csv", ["Signal", "Measure", *MODELS.values()], per_measure)
    save("by_scan.csv", ["Signal", "Model", "T1", "FLAIR"], split)
    save("paired.csv", ["Signal", "Contrast", "Gap", "Lower 95%", "Upper 95%", "Positive", "Measures", "Clear by rule"], gaps)
    print("Recount passed. Shuffled mean", r["shuffled"], "maximum prior difference", r["max_reference_error"])
    for g, row in r["groups"].items():
        print(g, "three runs", row["median3"])


if __name__ == "__main__":
    check()
