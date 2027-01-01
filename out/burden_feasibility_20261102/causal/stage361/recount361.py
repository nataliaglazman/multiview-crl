"""Stage 361's rules counted again from score.json, in plain Python and without groups361.py.   python recount361.py score.json"""
import itertools
import json
import sys

sc = json.load(open(sys.argv[1]))
R, W = ([{r for r in range(16) if row[r]} for row in sc[k]] for k in ("right", "wrong"))
LR = [set().union(*(R[j] for j in js)) for js in sc["lobes"].values()]
LW = [set.intersection(*(W[j] for j in js)) - r for js, r in zip(sc["lobes"].values(), LR)]


def table(what, groups, most):
    right, wrong = (R, W) if what.startswith("measures") else (LR, LW)
    keep = [(set(g), right[j], wrong[j]) for g, j in zip(groups, sc["of"][what], strict=True) if 1 <= len(g) <= most]
    n, named = len(keep), sum(len(g) for g, _, _ in keep)
    if not n:
        return {"small": 0}
    chance = 0
    for g, r, _ in keep:  # a random group of this size holds a right region: counted out
        sets = list(itertools.combinations(range(16), len(g)))
        chance += sum(bool(r & set(s)) for s in sets) / len(sets)
    return {"of": len(groups), "small": n, "right one": sum(bool(g & r) for g, r, _ in keep), "share": sum(bool(g & r) for g, r, _ in keep) / n, "chance": chance / n,
            "only wrong": sum(g <= w for g, _, w in keep) / n, "regions right": sum(len(g & r) for g, r, _ in keep) / named, "by chance": sum(len(g) * len(r) / 16 for g, r, _ in keep) / named}


print("A", {t: table("measures", sc["groups"][t]["R"]["measures"], 4) for t in ("plain", "sensitive")}, "stage 320", table("measures", sc["current"]["measures"], 4))
print("B", {k: table("lobes 8%", g, 8) for k, g in (("stage 320", sc["current"]["lobes 8%"]), ("plain", sc["groups"]["plain"]["R"]["lobes 8%"]), ("sensitive", sc["groups"]["sensitive"]["R"]["lobes 8%"]))})
m = sc["markers"]["ptau217"]
s = m["T1"]["all"]
part, test = sorted((abs(p - s), p) for p in (0.04, 0.08, 0.16))[0][1], "plain" if s >= 0.16 else "sensitive"
print("C strength", s, "judged at", part, test, {k: table(f"{k} {part:.0%}", sc["groups"][test]["R"][f"{k} {part:.0%}"], 8) for k in ("measures", "lobes")}, "shuffled", sc["noise"][test]["ptau217"])
print("D", {k: m[k][test] for k in ("T1", "FLAIR", "scanner")})
