"""Make the fixed groups, model paths, and reference means from local group reports."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
def load(name):
    return json.loads((ROOT.parent / name).read_text())


def design():
    sets = load("stage314/out/result.json")["sets"]
    group = {g: sets[g + " third"] for g in ("faint", "middle", "strong")}
    names = sum(group.values(), [])
    ref = load("stage330/score_r2.json")
    assert all(len(x) == 64 for x in group.values())
    assert len(set(names)) == 192 and set(names) == set(sets["average"])
    assert set(names) == {ref["names"][j] for j in ref["tables"]["whole"]["readable"]}
    prior = ref["tables"]["own"]["per_measure"]
    check = {a: {g: mean(prior[a][ref["names"].index(n)] for n in measures)
                 for g, measures in {**group, "all": names}.items()} for a in ("R1", "F16")}
    codes, cat = {}, load("stage328/codes328.json")
    for seed, sha in [(42, "8e14e1679c13"), (1, "728fb4f9e34c"), (2, "7fa6fdb5dec1")]:
        for arm in ("R1", "P1t"):
            codes[f"{arm}_s{seed}"] = cat[arm][str(seed)]
        assert codes[f"R1_s{seed}"]["step"] == codes[f"P1t_s{seed}"]["step"]
        tag = f"F16_s{seed}"
        codes[tag] = dict(file=f"stage330/joined/{tag}.npz", sha=sha, stops=ref["joined"][tag]["stops"])
    codes["Ap_s42"] = dict(file="stage352/joined/Ap_s42.npz", sha="ce88f95a1a57", stops=codes["F16_s42"]["stops"])
    return dict(groups=group, models=codes, reference=check)


if __name__ == "__main__":
    (ROOT / "design.json").write_text(json.dumps(design(), indent=2) + "\n")
