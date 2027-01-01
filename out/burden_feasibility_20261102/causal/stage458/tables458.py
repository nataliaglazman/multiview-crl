"""Stage 458: the report's tables, from back/*.json. Never re-scores."""
import json
from pathlib import Path

r = json.loads((Path(__file__).parent / "back/result.json").read_text())
k, T, V = r["known"], r["choice"]["tests"], r["choice"]["ways"]
t = lambda x: "/".join(f"{100 * v:.0f}" for v in x)  # noqa: E731
print(json.dumps(r["gates"]), json.dumps(k["people"]), json.dumps(k["causes: one place, whole brain, by half"]), sep="\n")
for w, v in k["words"].items():
    print(w, "=", v)
for q, v in k["found"].items():
    g = k["gaps"][q]
    print(q, {m[:5]: t(x.values()) for m, x in v.items()}, *(f"| {p[:5]}-{p.split(' - ')[1][:5]} {100 * x['gap']:+.1f} [{100 * x['low']:+.1f}, {100 * x['high']:+.1f}] ({100 * x['one place']:+.0f}/{100 * x['whole brain']:+.0f})" for p, x in g.items()))
print({q: [round(100 * c, 1) for c in g["contrastive - autoencoder"]["copies"]] for q, g in k["gaps"].items() if q.startswith("177") and "best" in q and "tuned" not in q})
for h, v in r["choice"]["chosen"]["177"].items():
    for u, w in v.items():
        for arm, m in w.items():
            for q, c in m.items():
                print(h, "|", u, "|", arm, "|", q, "|", {x: [T[y["T1"]], T[y["FLAIR"]], V[y["both"][0]], T[y["both"][1]]] for x, y in c.items()})
for q, v in k["every test: one place, whole brain"].items():
    if q.startswith("177") and "tuned" not in q:
        for w in ("T1", "both" if "both" in v else "side by side"):
            print(q, w, " ".join(f"{n.replace('all, ridge ', 'r').replace('first ', 'k')}:{t(x)}" for n, x in v[w].items()))
