"""Stage 446: the group numbers for the pictures, short.   python draw446.py"""
import json
from pathlib import Path

import numpy as np

H = Path(__file__).parent / "back"
r, c = json.loads((H / "result.json").read_text()), json.loads((H / "centres.json").read_text())
G = r["real"]["graphs"]
C3 = ["contrastive_42", "contrastive_1", "contrastive_2"]


def share(g, nets, views):
    return np.mean([G[g]["codes"][f"{n}/{v}"]["share"] for n in nets for v in views], 0)


VERSIONS = {"one scan": ("T1", "FLAIR"), "average": ("average",), "across": ("across",)}
out = {"parcels": c, "graphs": {}, "style": {}}
for g, x in G.items():
    n = x["nodes"]
    q = out["graphs"][g] = {"people": x["people"], "nodes": n, "order": "upper triangle, row by row, whole percent", "share": {}}
    for m, nets in (("contrastive", C3), ("autoencoder", ["autoencoder_42"]), ("untrained", ["untrained_42"])):
        for v, views in VERSIONS.items():
            if f"{nets[0]}/{views[0]}" in x["codes"]:
                s = share(g, nets, views)
                q["share"][f"{m}|{v}"] = [int(round(100 * s[i, j])) for i in range(len(n)) for j in range(i + 1, len(n))]
s = r["style"]
R = s["real"]["unseen, site and settings"]["codes"]
out["style"] = {"pairs, in order": s["pairs, in order"]} | {m: {k: np.round(np.mean([R[n]["pairs"][k] for n in nets], 0), 3).tolist() for k in ("within, age and sex beside", "across, age and sex beside")} for m, nets in (("contrastive", C3), ("autoencoder", ["autoencoder_42"]))}
out["group rule, unseen, sensitive"] = {k.split("|")[0]: {m: v["parcels"] for m, v in x["sensitive"].items()} for k, x in r["real"]["places"].items() if k.endswith("|unseen")}
(H / "draw446.json").write_text(json.dumps(out, separators=(",", ":")))
print(len((H / "draw446.json").read_text()))
chain = {"unseen": [("APOE4", "ab42_40"), ("ab42_40", "ptau217"), ("ptau217", "nfl"), ("APOE4", "ptau217"), ("ab42_40", "nfl"), ("ab42_40", "cognition"), ("ptau217", "cognition"), ("nfl", "cognition"), ("age", "ab42_40"), ("age", "ptau217"), ("age", "nfl"), ("age", "cognition")]}
chain["unseen, site and settings"] = chain["everyone"] = chain["everyone, site and settings"] = chain["unseen"]
chain["everyone, with PET"] = [("APOE4", "amyloid"), ("ab42_40", "amyloid"), ("amyloid", "tau"), ("ptau217", "tau"), ("ptau217", "amyloid"), ("tau", "nfl"), ("tau", "cognition"), ("amyloid", "cognition"), *chain["unseen"]]
for g, x in G.items():
    n = x["nodes"]
    print("==", g)
    for m, nets in (("contrastive", C3), ("autoencoder", ["autoencoder_42"])):
        for v, views in VERSIONS.items():
            if f"{nets[0]}/{views[0]}" not in x["codes"]:
                continue
            a = share(g, nets, views)
            brain = {k: round(float(a[:16, n.index(k)].max()), 2) for k in n[16:]}
            print(m, v, " ".join(f"{p}-{q}:{a[n.index(p), n.index(q)]:.2f}" for p, q in chain[g]), "| strongest parcel:", brain, "| parcel links", round(float(a[:16, :16].sum() / 2), 1))
