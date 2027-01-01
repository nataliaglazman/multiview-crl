"""Stage 448: the group numbers for the pictures, short, in stage 446's format.   python draw448.py [FOLDER]"""
import json
import sys
from pathlib import Path

H = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "back"
r = json.loads((H / "result.json").read_text())
KEEP = {"contrastive": "contrastive", "autoencoder": "autoencoder", "untrained": "untrained"}
out = {"parcels": "as in stage 446", "graphs": {}, "whole": {}, "style": {}}
for g, x in r["real"]["graphs"].items():
    n = x["nodes"]
    q = out["graphs"][g] = {"people": x["people"], "nodes": n, "order": "upper triangle, row by row, whole percent", "share": {}}
    for m in KEEP:
        for v, views in {"one scan": ("T1", "FLAIR"), "average": ("average",)}.items():
            s = [x["models"][f"{m}/{w}"]["share"] for w in views if f"{m}/{w}" in x["models"]]
            if s:
                q["share"][f"{m}|{v}"] = [int(round(100 * sum(z[i][j] for z in s) / len(s))) for i in range(len(n)) for j in range(i + 1, len(n))]
for k, v in r["whole"]["table"].items():
    if k.endswith("both|all"):
        out["whole"][k.split("|")[0]] = {m: {"left": round(100 * v[m]["false association left"]["gap"], 1), "low": round(100 * v[m]["false association left"]["low"], 1), "high": round(100 * v[m]["false association left"]["high"], 1), "wrong": round(100 * v[m]["wrong links"], 1)} for m in ("seven", "all")}
out["style"] = {m: v["one-scan part, age and sex beside"] for m, v in r["style"]["models"].items()}
s = json.dumps(out, separators=(",", ":"))
(H / "draw448.json").write_text(s)
print(len(s))
