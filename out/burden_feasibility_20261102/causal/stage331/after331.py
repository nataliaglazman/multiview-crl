"""Stage 331, after the result, described only: how firm is each verdict? Uses the group numbers in out/result.json, no per-person data.
python3 after331.py out/result.json out/after.json"""
import json, sys
import numpy as np
j = json.load(open(sys.argv[1])); r = np.random.default_rng(0); out = {}
rows, study = ({c: np.array(v) for c, v in j[k].items()} for k in ("rows", "study"))
half = lambda x: 1.96 * 2 * x.std(-1)  # as in the rule: 80% subsets
for name, a, b in (("A, contrastive minus autoencoder", "R", "A"), ("B, regions minus contrastive", "E", "R"), ("no rule, regions minus autoencoder", "E", "A")):
    d = rows[a].mean(0) - rows[b].mean(0); s = study[a].mean(0) - study[b].mean(0); gap, sub = d[0], d[1:]
    low = gap - half(sub[r.integers(400, size=(20000, 400))])  # the lower end with other draws of 400 subsets
    boot = s[r.integers(400, size=(20000, 400))].mean(1)       # the gap with other draws of 400 studies
    out[name] = o = {"gap": float(gap), "interval": [float(gap - half(sub)), float(gap + half(sub))], "lower end with other subsets, 5% to 95%": np.percentile(low, [5, 95]).round(4).tolist(), "lower end above 0": float((low > 0).mean()),
                     "gap with other studies, 95%": np.percentile(boot, [2.5, 97.5]).round(4).tolist(), "gap at least .05 with other studies": float((boot >= .05).mean()),
                     "first and second half of the studies": [float(s[:200].mean()), float(s[200:].mean())], "studies: ahead, equal, behind": [float((s > 1e-9).mean()), float((abs(s) <= 1e-9).mean()), float((s < -1e-9).mean())],
                     "subsets in which it is ahead": float((sub > 0).mean())}
    print(name); [print("   ", k, np.round(v, 4)) for k, v in o.items()]
C = j["codes"]; drawn = np.array(j["drawn"]).sum(0); print("times each measure drives the treatment or the outcome", dict(zip(j["nodes"], drawn.tolist())))
for how in ("both", "one"):
    for a, b, n in (("R", "A", "contrastive - autoencoder"), ("E", "R", "regions - contrastive")):
        g = {m: C[how][a]["link found"][m] - C[how][b]["link found"][m] for m in j["nodes"]}; out[f"links found, {how}, {n}"] = g; print(how, n, {m: round(v, 2) for m, v in g.items()})
json.dump(out, open(sys.argv[2], "w"), indent=1)
