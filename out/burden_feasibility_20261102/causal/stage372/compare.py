"""Label-free ways to pick a model, using identical panels and pass criteria."""
from collections import Counter
import csv
from itertools import combinations
import json
import math
from pathlib import Path

S = Path(__file__).resolve().parent
PANELS = {"e500": [42, 2, 3, 4, 5], "ae500": list(range(6, 16))}


def compare(base, panels, original):
    saved = json.loads((S.parent / "stage84/panel.json").read_text())["q"]
    with (base / "scores_before_join.csv").open() as f:
        if original:
            scores = {(r["run"], r["scan"]): float(r["volume"]) for r in csv.DictReader(f)}
        else:
            scores = {(r["name"], v): float(r[v]) for r in csv.DictReader(f) for v in ("T1", "FLAIR")}
    choices = []
    for arm, seeds in panels.items():
        group = "recipe" if original else arm
        models = [f"{group}_{seed}" for seed in seeds]
        key = dict(zip(models, [f"c8_{arm}_s{s}" for s in seeds]))
        q = {(a, b): saved[f"{key[a]}|{key[b]}"] for a in models for b in models if a != b}
        assert all(math.isfinite(v) for v in q.values())
        high = {a: sum(scores[a, view] for view in ("T1", "FLAIR")) / 2 for a in models}
        low = {a: -v for a, v in high.items()}
        for k in (2, 3):
            for members in combinations(models, k):
                refs = models if k == 2 else members
                prediction = {a: min(q[a, b] for b in refs if b != a) for a in members}

                def best(values):
                    top = max(values[a] for a in members)
                    return [a for a in members if values[a] == top]
                choices.append((arm, k, members, best(low), best(high), best(prediction)))

    analysis = json.loads((base / "result.json").read_text())
    with (base / "by_run.csv").open() as f:
        labels = {f"{r['method']}_{r['seed']}": int(r['complete']) for r in csv.DictReader(f)}
    counts = {name: Counter() for name in (*panels, "all")}
    for arm, k, members, low, high, pred in choices:
        yes = sum(labels[x] for x in members)
        if not yes or (k == 2 and yes == 2):
            continue
        for tag in (["pairs"] if k == 2 else ["triples"] if yes == k else ["triples", "mixed"]):
            for target in (arm, "all"):
                c = counts[target]
                c[tag] += 1
                c[tag + "_chance"] += yes / k
                for name, top in (("low", low), ("high", high), ("prediction", pred)):
                    c[tag + "_" + name] += sum(labels[x] for x in top) / len(top)
    prev = analysis["groups"]["recipe"]["volume"]["within"] if original else analysis["total"]
    if prev:
        assert counts["all"]["pairs"] == prev["pairs"]
        assert counts["all"]["pairs_low" if original else "pairs_high"] == prev["wins"]
    for c in counts.values():
        for tag in ("pairs", "triples", "mixed"):
            c[tag + "_chance"] = round(c[tag + "_chance"], 8)
    result = json.dumps(counts, indent=2, allow_nan=False)
    (base / "compare.json").write_text(result + "\n")
    print(base.name, counts["all"])


def triples_all():
    # Descriptive only, reversing the original prediction after seeing those three groups.
    with (S / "by_run.csv").open() as f:
        rows = list(csv.DictReader(f))
    report = {}
    for group in ("recipe", "aninfonce", "euc"):
        members = [r for r in rows if r["method"] == group]
        mixed = [t for t in combinations(members, 3) if 0 < sum(int(r["complete"]) for r in t) < 3]
        assert len(set(r["volume"] for r in members)) == len(members)
        ok = sum(int(max(t, key=lambda r: float(r["volume"]))["complete"]) for t in mixed)
        report[group] = dict(high=ok, mixed=len(mixed))
    (S / "high_triples.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    compare(S, PANELS, True)
    triples_all()
    if (S / "more/result.json").is_file():
        compare(S / "more", {a: PANELS["e500"] for a in ("e100", "harm", "tau1")}, False)
