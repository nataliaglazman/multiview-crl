"""Cross-check reported results from raw columns. Run after the full simulation."""
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(file):
    with (ROOT / file).open() as f:
        return list(csv.DictReader(f))


def paired(draws, seed):
    rng = np.random.default_rng(seed)
    vals = [mean(row[0] for row in draws)]
    vals.extend(mean(draws[k, j] for k in rng.integers(3, size=3)) for j in range(1, 1001))
    return [vals[0], *np.quantile(vals[1:], [.025, .975])]


def check_real():
    d = {(r["mm"], r["measure"], r["comparison"], r["metric"]):
         [float(r[k]) for k in ("mean", "lo", "hi")] for r in read("anatomy.csv")}
    for mm, path, codes in [("1","427","ncba"), ("2","420","msbq")]:
        with np.load(ROOT.parent / f"stage{path}/back/draws.npz") as z:
            a, b, c, e = [z[f"{k}_side"][:,:,0] for k in codes]
            delta = (a-b) - (c-e)
            np.testing.assert_allclose(paired(delta, [406,3]), d[mm,"whole","change","both"], atol=1e-12)
        folder, keys = ("now", "ncbe") if mm == "2" else ("late","yzxp")
        with np.load(ROOT.parent / f"stage447/back/{folder}/draws.npz") as z:
            for group in ("all","faint"):
                x = {k:z[f"{k}|side|{group}"] for k in keys}
                gap = x["y"] - x["z"] - (x["x"] - x["p"]) if mm == "1" else x["n"] - x["b"] - (x["c"] - x["e"])
                np.testing.assert_allclose(paired(gap,0), d[mm,group,"change","both"], atol=1e-12)
    print("Six changes in lead reproduced independently from original group arrays.")


def check_simulation():
    scores = defaultdict(dict)
    for row in read("scores.csv"):
        if row["view"] == "both" and row["seed"] != "0":
            scores[row["model"]][row["seed"]] = mean(map(float, list(row.values())[4:]))
    avg = {name:mean(by_seed.values()) for name,by_seed in scores.items()}
    assert len(avg) == 12 and all(len(x) == 3 for x in scores.values())
    assert max((v,k) for k,v in avg.items() if k[0]=="A")[1] == "Across13"
    for row in read("comparisons.csv"):
        a, b = row["first"], row["second"]
        np.testing.assert_allclose(avg[a]-avg[b], float(row["mean"]), atol=1e-12)
        for seed in ("42", "1", "2"):
            delta = scores[a][seed]-scores[b][seed]
            assert abs(delta-float(row["s"+seed])) < 1e-12
            if row["purpose"] == "decision":
                assert delta < 0
    print("Every decision contrast negative in all three paired seeds.")
    methods = {r["model"]:np.array(list(r.values())[2:],float) for r in read("linear.csv")}
    assert len(methods)==5 and np.isfinite(np.stack(list(methods.values()))).all()
    best = max([max(avg.values())]+[methods[k].mean() for k in ("global","unfiltered","shuffled")])
    delta = methods["paired"].mean()-best
    safety = (methods["paired"]-methods["unfiltered"]).min()
    print("Paired local filtering", "passes" if delta >= .015 and safety >= -.02 else "fails",
          "gap", round(delta,5), "worst change vs unfiltered", round(safety,5))
    print("64 numbers reading burden at .40 or higher", [k for k,v in methods.items() if v[2] >= .40])


def check_links():
    for p in ROOT.glob("*.md"):
        for ref in re.findall(r'\]\(([^)]+)\)', p.read_text()):
            if not ref.startswith("https://"):
                assert (ROOT / ref).exists(), (p.name, ref)
    print("All local links resolve.")


if __name__ == "__main__":
    check_real()
    check_simulation()
    check_links()
