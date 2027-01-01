"""Stage 452: the report's tables and the short file for pictures, from back/*.json. Never re-scores.   python tables452.py [FOLDER]"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "back")
R = {n: json.loads((D / f"{n}.json").read_text()) for n in ("result", "known", "codes", "choice", "blocks", "real")}
print(R["result"]["gates"], json.dumps(R["choice"]["chosen"]), sep="\n")
t = lambda x: f"{100 * x:.0f}"  # noqa: E731
print("no link / right place / wrong place / whole or large | false links")
for k, v in R["known"]["table"].items():
    print("==", k)
    for w, x in v.items():
        print(f"  {w:13s}", *(f"{f}: " + "/".join(t(x[f][s]) for s in x[f]) for f in ("place", "whole")), "| both, no link", t(x["both"]["no link"]), "| false", f"{100 * x['false links']:.1f}", "" if w == "today" else R["known"]["gaps"][k][w]["words"])
        if w != "today":
            g = R["known"]["gaps"][k][w]
            print("      ", *(f"{s} {100 * g[s]['gap']:+.0f} [{100 * g[s]['low']:+.0f}, {100 * g[s]['high']:+.0f}]" for s in ("both: no link", "place: no link", "whole: no link", "place: right place", "place: wrong place")))
for m, v in R["blocks"]["networks"].items():
    print(m, json.dumps(v))
for m, v in R["codes"].items():
    print(m, {a: b["one-scan part"] for a, b in v.items()})
out = {"parcels": "as in stage 446; 'shared' is the extra node", "graphs": {g: {q: v[q] for q in ("people", "nodes", "order", "share")} for g, v in R["real"].items()}}
s = json.dumps(out, separators=(",", ":"))
(D / "draw452.json").write_text(s)
print("draw452.json", len(s))
for g, v in R["real"].items():
    n, at = v["nodes"], {}
    q = 0
    for i in range(len(n)):
        for j in range(i + 1, len(n)):
            at[n[i], n[j]] = q
            q += 1
    for m, x in v["share"].items():
        out_ = [n[j] for j in range(17, len(n))]
        print(g, "|", m, "| shared:", {b: x[at["shared", b]] for b in out_}, "| strongest parcel:", {b: max((x[at[p, b]], p) for p in n[1:17]) for b in out_[3:]})
        print("     chain", {f"{a}-{b}": x[at[a, b]] for i, a in enumerate(out_) for b in out_[i + 1:] if x[at[a, b]] >= 50})
