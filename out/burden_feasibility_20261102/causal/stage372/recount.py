"""Reproduce primary per-model scores and exact permutation probabilities independently."""
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
out = json.loads((S / "result.json").read_text())
with (S / "by_run.csv").open() as f:
    data = list(csv.DictReader(f))
old = json.loads((S.parent / "stage96/a.json").read_text())
n_checks = 0


def wins(scores, labels, hardware):
    pairs = [(i, j) for i, j in itertools.permutations(range(len(labels)), 2)
             if labels[i] and not labels[j] and hardware[i] == hardware[j]]
    return sum(1 if scores[i] < scores[j] else .5 if scores[i] == scores[j] else 0 for i, j in pairs), len(pairs)


for key, table in out["groups"].items():
    q = table["volume"]
    tests = json.loads((S.parent / f"stage116/main8{key}.json").read_text())
    by_file = {Path(r["path"]).stem: r for r in list(old.values()) + list(tests.values())}
    rows = [r for r in data if r["method"] == key]
    scores, labels, hw = [], [], []
    for row in rows:
        seed = int(row["seed"])
        name = f"{key}_{seed}"
        with np.load(S / "blind" / (name+".npz")) as archive:
            expand = math.fsum(archive["metrics"][:, :, 0].ravel()) / 2000
        assert abs(expand - float(row["volume"])) < 1e-10
        suffix = "" if seed == 42 else f"_s{seed}" if seed < 6 else f"_a100_s{seed}"
        target = "codebatch_predict1" + ("" if key == "recipe" else "_"+key) + "_c8_20k" + suffix
        matches = [a for path, a in by_file.items() if path.endswith(target)]
        assert len(matches) == 1, target
        label = min(v for view in ("T1", "FLAIR") for v in matches[0][view]["kernel"]) >= .4
        assert label == bool(int(row["complete"]))
        scores.append(expand)
        labels.append(label)
        hw.append(6 <= seed <= 15)
        n_checks += 1
    n = len(labels)
    for part, blocks in ((q, [True] * n), (q["within"], hw)):
        right, count = wins(scores, labels, blocks)
        assert right == part["wins"] and count == part["pairs"]
        nr, as_good = 0, 0
        for positives in itertools.combinations(range(n), sum(labels)):
            if sum(blocks[i] for i in positives) != sum(b and y for b, y in zip(blocks, labels)):
                continue
            nr += 1
            a = [i in positives for i in range(n)]
            as_good += wins(scores, a, blocks)[0] >= right
        assert nr == part["permutations"] and as_good/nr == part["p"]
    print(key, "scores, labels, pooled and stratified win counts and exact probabilities match")
assert n_checks == len(data) == 35


# Independent count for the follow-up. Treat each seed as a block in the second test.
more = S / "more"
if (more / "result.json").is_file():
    frozen = json.loads((more / "result.json").read_text())["total"]
    extra = json.loads((more / "readouts.json").read_text())
    with (more / "by_run.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 15
    scores, labels, hw, seeds = [], [], [], []
    for r in rows:
        key = r["method"] + "_" + r["seed"]
        with np.load(more / "blind" / (key + ".npz")) as a:
            high = math.fsum(a["metrics"][:, :, 0].ravel()) / 2000
        assert abs(high - float(r["volume"])) < 1e-10
        label = all(value >= .4 for view in extra[key]["kernel"] for value in view)
        assert label == bool(int(r["complete"]))
        scores.append(-high)
        labels.append(label)
        hw.append(r["method"])
        seeds.append(int(r["seed"]))
    right, count = wins(scores, labels, hw)
    if frozen:
        assert right == frozen["wins"] and count == frozen["pairs"]
        possible = []
        for method in sorted(set(hw)):
            indexes = [i for i in range(15) if hw[i] == method]
            possible.append(list(itertools.combinations(indexes, sum(labels[i] for i in indexes))))
        independent = []
        for parts in itertools.product(*possible):
            pos = set(itertools.chain.from_iterable(parts))
            independent.append(wins(scores, [i in pos for i in range(15)], hw)[0])
        assert len(independent) == frozen["permutations"]
        assert sum(x >= right for x in independent) / len(independent) == frozen["p"]
        lookup = dict(zip(zip(hw, seeds), labels))
        blocks = []
        for perm in itertools.permutations(sorted(set(seeds))):
            seed_map = dict(zip(sorted(set(seeds)), perm))
            changed = [lookup[m, seed_map[s]] for m, s in zip(hw, seeds)]
            blocks.append(wins(scores, changed, hw)[0])
        assert len(blocks) == 120 and sum(x >= right for x in blocks) / 120 == frozen["same_seed_p"]
    else:
        assert count == 0
    print("Follow-up means, pass rule, higher-volume pairs and both permutation tests reproduced.")

