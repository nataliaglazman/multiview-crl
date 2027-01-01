"""Stage 456: the report's tables, from back/*.json. Never re-scores."""
import json
from pathlib import Path

r = json.loads((Path(__file__).parent / "back/result.json").read_text())
t = lambda x: "/".join(f"{100 * v:.0f}" for v in x)  # noqa: E731
k = r["known"]
print(r["gates"], k["people"], k["causes: one place, whole brain, by half"], json.dumps(k["words"]), sep="\n")
for q, v in k["found"].items():
    print(q, {m: t(x.values()) for m, x in v.items()})
    for p, g in k["gaps"][q].items():
        print("    ", p, *(f"{100 * g[s]:+.1f}" for s in ("gap", "low", "high")), "| place, whole", f"{100 * g['one place']:+.1f} {100 * g['whole brain']:+.1f} | copies", [round(100 * c, 1) for c in g["copies"]])
for s, v in r["choice"]["chosen"].items():
    for arm, w in v.items():
        print(s, arm, json.dumps(w))
for q, v in k["found by number of patterns"].items():
    print(q, {w: " ".join(f"{n}:{t(x)}" for n, x in y.items()) for w, y in v.items()})
print(json.dumps(r["parts"], indent=0)[:3500])
for g, v in r["real"].items():
    print(g, v["people"], v["nodes"])
    for c, x in v["share of repeats, %, by copy"].items():
        print("   ", c, x)
