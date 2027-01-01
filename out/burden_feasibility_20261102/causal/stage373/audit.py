"""Recount from the spectra, checked one model at a time, and the per-view factor table."""
from collections import defaultdict
import csv
import json
import math

import numpy as np
from roster import S, runs, sha
from extra_runs import extra
from score import read_one


def main():
    frozen = json.loads((S/"manifest.json").read_text())
    assert frozen["decisions"] == sha(S/"decisions.csv")
    result = json.loads((S/"results.json").read_text())
    with (S/"by_model.csv").open() as f:
        rows = {r["name"]: r for r in csv.DictReader(f)}
    values = defaultdict(list)
    with (S/"per_factor.csv").open() as f:
        for r in csv.DictReader(f):
            values[r["group"]].append({k:float(v) for k,v in r.items() if k not in ("group", "name", "view")})
    for group, samples in values.items():
        assert len(samples) == 2*sum(r["group"] == group for r in rows.values())
        common = sorted(k for k in samples[0] if max(r[k] for r in samples) < .4)
        assert common == sorted(result["groups"][group]["named"]["common"]["both"])
    tally = defaultdict(lambda: [0, 0, 0, 0])
    for g, _, name, _ in runs():
        p = S/"blind"/(name+".npz")
        with np.load(p) as d:
            sig = np.sqrt(np.maximum(0, d["eig"][:, :, 0, :]))
            each = np.prod(sig, axis=-1) / (np.linalg.norm(sig, axis=-1)/math.sqrt(sig.shape[-1]))**sig.shape[-1]
            assert np.all((each >= 0) & (each <= 1 + 1e-12))
            v = math.exp(math.fsum(math.log(a) for a in each.flat)/each.size) if each.min() > 0 else 0.
        assert abs(v - float(rows[name]["fraction"])) < 1e-10
        assert (v < .10) == bool(int(rows[name]["warning"])) == bool(read_one(p)["warning"])
        for group in ("all", g):
            i = int(rows[name]["complete"]) * 2 + int(v >= .10)
            tally[group][i] += 1
    for g, counts in tally.items():
        table = result["pooled" if g == "all" else "groups"][g]["warning"]
        assert counts == [table[k] for k in ("caught","missed","false_alarm","cleared")]
    print("Verified all", len(rows), "individual volumes and warnings, common omissions, and counts.")
    if not (S/"extra_results.json").is_file():
        return
    results = json.loads((S/"extra_results.json").read_text())
    doc = json.loads((S/"extra_manifest.json").read_text())
    assert doc["decisions"] == sha(S/"extra_decisions.csv")
    with (S/"extra_by_model.csv").open() as f:
        more = {r["name"]:r for r in csv.DictReader(f)}
    with (S/"extra_factors.csv").open() as f:
        for r in csv.DictReader(f):
            values[r["group"]].append({k:float(v) for k,v in r.items() if k not in ("group", "name", "view")})
    for g, _, name, _ in extra():
        file = S/"blind"/(name+".npz")
        assert sha(file) == doc["models"][name]["scores"]
        warning = read_one(file)["warning"]
        assert int(more[name]["warning"]) == warning
        i = 2*int(more[name]["complete"]) + 1-warning
        tally[g][i] += 1
        tally["all"][i] += 1
    for g in ("lean","suff"):
        assert len(values[g]) == 20
        common = sorted(f for f in values[g][0] if max(r[f] for r in values[g]) < .4)
        assert common == sorted(results[g]["named"]["common"]["both"])
    for key, g in (("all_100","all"),("lean","lean"),("suff","suff")):
        table = results[key]["warning"]
        assert tally[g] == [table[k] for k in ("caught","missed","false_alarm","cleared")]
    print("Also verified 20 additional decisions, shared misses, and combined table.")


if __name__ == "__main__":
    main()
