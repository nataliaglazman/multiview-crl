"""Apply the prewritten comparison to the full score table and retain every factor."""
import json

import numpy as np
import pandas as pd

from anatomy import ROOT, SEEDS

PRIMARY = "Cwithin1"
ARMS = ["C", "A", "Lwithin", "Lcross"] + [
    f"{main}{local}{ratio}" for main in ("C", "A")
    for local in ("within", "cross") for ratio in (1, 13)
]


def main():
    data = pd.read_csv(ROOT / "scores.csv")
    names = data.columns[4:]
    assert len(names) == 8 and len(data) == 113 and data.notna().all().all()
    assert not data.duplicated(["model", "seed", "view"]).any()
    np.testing.assert_allclose(data["mean"], data[names].mean(axis=1))
    assert data.query("model=='truth'")["mean"].item() > .90
    assert data.query("model=='shuffled'")["mean"].item() < .02
    trained = data[data.model.isin(ARMS)]
    assert len(trained) == 108 and set(trained.seed) == set(SEEDS)
    both = trained.query("view=='both'").set_index(["model","seed"])["mean"].unstack()[list(SEEDS)]
    out = data.groupby(["model","view"])["mean"].mean().unstack()
    for view in ("T1", "FLAIR", "both"):
        x = data[data.view == view].groupby("model")[list(names)].mean()
        out[f"weakest_{view}"] = x.min(axis=1)
        out[f"name_{view}"] = x.idxmin(axis=1)
        if view == "both":
            out = out.join(x)
    out["added_by_FLAIR"] = out.both - out.T1
    out.to_csv(ROOT / "means.csv")
    print(out[["T1", "FLAIR", "both", "weakest_both", "name_both"]].round(4).to_string())
    best_ae = out.loc[[m for m in ARMS if m.startswith("A")], "both"].idxmax()
    comparators = ["Ccross13", "Cwithin13", best_ae, "Lwithin", "Lcross"]
    pairs = []
    def compare(a, b, purpose):
        paired = both.loc[a] - both.loc[b]
        pairs.append(dict(first=a, second=b, purpose=purpose, mean=paired.mean(),
                          **{f"s{k}": v for k, v in paired.items()},
                          T1=out.loc[a,"T1"] - out.loc[b,"T1"],
                          FLAIR=out.loc[a,"FLAIR"] - out.loc[b,"FLAIR"],
                          weakest=out.loc[a,"weakest_both"] - out.loc[b,"weakest_both"]))
    for model in comparators:
        compare(PRIMARY, model, "decision")
    passed = (all(p["mean"] >= .015 and min(p["s42"],p["s1"],p["s2"]) > 0 for p in pairs)
              and pairs[0]["weakest"] >= -.02)
    print(f"Best reconstruction {best_ae}. Primary passes {passed}.")
    for loc in ("within", "cross"):
        for main in ("A", "C"):
            compare(main + loc + "1", main + loc + "13", "ratio")
        for ratio in ("1", "13"):
            compare("C" + loc + ratio, "A" + loc + ratio, "main")
            for main in ("A", "C"):
                compare(main + loc + ratio, "L" + loc, "over local alone")
    for main in ("A", "C"):
        for ratio in ("1","13"):
            compare(main + "within" + ratio, main + "cross" + ratio, "local task")
    diff = pd.DataFrame(pairs)
    diff.to_csv(ROOT / "comparisons.csv", index=False)
    print(diff.head(5).round(4).to_string(index=False))
    raw = json.loads((ROOT / "simulation/runs.json").read_text())
    for s in SEEDS:
        assert len({r["audit"] for r in raw if r["seed"] == s}) == 1
    g = pd.DataFrame([dict(model=r["arm"], seed=r["seed"], step=step*25+1,
                           ratio=values[0], weight=values[1], cosine=values[2])
                      for r in raw for step, values in enumerate(r["history"])])
    assert len(g) == 8 * 3 * 60
    np.testing.assert_allclose(g.ratio, np.where(g.model.str.endswith("13"), 13, 1), atol=1e-5)
    g.groupby("model")[["ratio", "weight", "cosine"]].mean().to_csv(ROOT / "sim_gradients.csv")


if __name__ == "__main__":
    main()
