"""Attach held-out recovery results to frozen single-checkpoint decisions."""
import csv
import json
from itertools import chain

import numpy as np

from grade import FACTORS
from roster import S, FAMILIES, NEW, TARGETS, runs, sha

RULES = ["warning", "strict", "loose", "t1", "flair", "first", "second",
         "shaped_warning", "matched_warning", "correlation_warning"]


def flag(r, rule):
    return float(r[rule]) < .10 if rule in {"t1", "flair", "first", "second"} else bool(int(r[rule]))


def confusion(rows, rule):
    failed = [r for r in rows if not r["complete"]]
    passed = [r for r in rows if r["complete"]]
    tp = sum(flag(r, rule) for r in failed)
    fp = sum(flag(r, rule) for r in passed)
    return dict(caught=tp, missed=len(failed)-tp, false_alarm=fp, cleared=len(passed)-fp,
                detection=tp / len(failed) if failed else None,
                specificity=1 - fp / len(passed) if passed else None)


def named(rows, outcomes):
    def values(key):
        return np.array([[r[key] for r in outcomes[row["name"]]["views"]] for row in rows])
    r = values("r2")
    c = values("centered")
    assert r.shape == c.shape == (len(rows), 2, len(FACTORS))
    counts = {}
    for j, factor in enumerate(FACTORS):
        u = r[:, :, j]
        counts[factor] = dict(both=int(np.all(u < .4, axis=1).sum()),
                              severe=int(np.all(u < .1, axis=1).sum()),
                              either=int(np.any(u < .4, axis=1).sum()),
                              centered_both=int(np.all(c[:, :, j] < .4, axis=1).sum()),
                              min=float(u.min()), max=float(u.max()),
                              t1=u[:, 0].tolist(), flair=u[:, 1].tolist())
    def all_miss(criterion):
        return [f for f, entry in counts.items() if entry[criterion] == len(rows)]
    common = {key: all_miss(key) for key in ("both", "severe", "either", "centered_both")}
    return dict(common=common, factors=counts)


def assess(rows):
    return {key: confusion(rows, key) for key in RULES}


def brief(rows, rule):
    c = confusion(rows, rule)
    return f"{c['caught']}/{c['caught'] + c['missed']} caught, {c['false_alarm']}/{c['false_alarm'] + c['cleared']} false alarms"


def auc(rows, field):
    # Descriptive ranking comparison only. Never used to make a warning.
    good = [float(r[field]) for r in rows if r["complete"]]
    bad = [float(r[field]) for r in rows if not r["complete"]]
    pairs = [float(a>b) + .5*float(a == b) for a in good for b in bad]
    return [sum(pairs), len(pairs)]


def main():
    assert sha(S/"decisions.csv") == json.loads((S/"manifest.json").read_text())["decisions"]
    with (S/"decisions.csv").open() as f:
        scores = {r["name"]: r for r in csv.DictReader(f)}
    truth = json.loads((S/"outcomes.json").read_text())
    assert len(scores) == len(truth) == 80
    groups = {g: [] for g in FAMILIES}
    combined = []
    for group, seed, n, _ in runs():
        t = truth[n]
        assert t["complete"] == (t["weakest"] >= .4)
        row = dict(group=group, seed=seed, **scores[n], complete=int(t["complete"]), weakest=t["weakest"])
        groups[group].append(row)
        combined.append(row)
    with (S/"by_model.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, combined[0], lineterminator="\n")
        w.writeheader()
        w.writerows(combined)
    report = {}
    for group, rows in groups.items():
        stats = report[group] = assess(rows)
        stats["ranking"] = {k: auc(rows, k) for k in ["log_volume", "fraction", "shaped", "matched"]}
        if group in TARGETS or group in NEW:
            stats["named"] = named(rows, truth)
        print(f"{group:13s}", brief(rows, "warning"), "range",
              [round(f([float(r['fraction']) for r in rows]), 5) for f in (min, max)])
        if "named" in stats:
            print("  common misses", stats["named"]["common"])
    mixed = [g for g, rows in groups.items() if 0 < sum(r["complete"] for r in rows) < len(rows)]
    qualifying = [g for g in NEW if g in TARGETS and report[g]["named"]["common"]["both"]]
    def pool(keys):
        return list(chain.from_iterable(groups[g] for g in keys))
    selections = dict(all=combined, mixed=pool(mixed), new=pool(NEW), prior=pool([g for g in groups if g not in NEW]),
                      projectors=pool(("proj_pc","proj_a100")), main_targets=pool(qualifying))
    tables = {k: assess(rows) for k, rows in selections.items()}
    print("Mixed groups", mixed)
    for label, rows in selections.items():
        print(label, brief(rows, "warning"))
    for key in RULES:
        print(f"{key:22s}", brief(combined,key), "mixed", brief(selections["mixed"], key))
    usable = {k: bool(qualifying and all(report[g][k]["detection"] >= .8 for g in qualifying)
                      and tables["all"][k]["specificity"] >= .8 and tables["mixed"][k]["detection"] >= .8)
              for k in RULES}
    verdict = "no qualifying family" if not qualifying else "useful" if usable["warning"] else "failed"
    result = dict(primary=verdict, qualifying=qualifying, mixed=mixed, reaches_target=usable,
                  groups=report, pooled=tables)
    print("Primary", verdict, "qualifying", qualifying, "criteria", usable)
    (S/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    with (S/"per_factor.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "name", "view", *FACTORS])
        for r in combined:
            for v, vals in zip(("T1", "FLAIR"), truth[r["name"]].get("views", [])):
                w.writerow([r["group"], r["name"], v, *vals["r2"]])


if __name__ == "__main__":
    main()
