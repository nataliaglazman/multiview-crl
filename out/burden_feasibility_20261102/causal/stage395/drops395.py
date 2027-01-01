"""Stage 395: how much the mean bias falls when the new public network stands beside our regions (reading of stage 384's saved parts).
    python drops395.py script              prints the plain-python script for the cluster (weights + groups_body.py)
    python drops395.py old PARTS           stage 376's published drops again, from its own parts
    python drops395.py new GROUPS.json OUT.json
Interval as stage 344/376: people and training runs drawn again together, middle of three runs."""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
L = json.loads((H.parent / "stage371/measures371.json").read_text())["measures"]
FAM = np.array([m["family"] for m in L]); KINDS = list(dict.fromkeys(FAM))
W = {f: (FAM == f) / (FAM == f).sum() for f in KINDS}
W = {"253, families alike": sum(W.values()) / 4, "253, plain mean": np.full(253, 1 / 253), **W}
assert len(KINDS) == 4
AGAIN = np.random.default_rng(344).integers(0, 3, (1000, 3))
def drawn(x):
    assert x.shape == (3, 1001)
    return np.concatenate([[np.median(x[:, 0])], np.median(x[AGAIN, np.arange(1, 1001)[:, None]], axis=1)])
def ends(x): return [float(x[0]), *map(float, np.percentile(x[1:], [2.5, 97.5]))]
def drops(get, pairs, hows):
    out = {}
    for scans, hs in hows.items():
        for name, (p, q) in pairs.items():
            for g in W:
                x = {a: np.mean([np.array([get(a, r, h, g) for r in range(3)]) for h in hs], 0) for a in (p, q)}
                out[f"{name}; {scans}; {g}"] = ends(drawn(x[p]) - drawn(x[q]))
    return out
if __name__ == "__main__":
    if sys.argv[1] == "script":
        print("import array, json, struct, sys, zipfile\nW = " + repr({g: [(int(j), float(w[j])) for j in np.flatnonzero(w)] for g, w in W.items()}))
        print((H / "groups_body.py").read_text())
    elif sys.argv[1] == "old":
        import glob
        from collections import defaultdict
        d = defaultdict(dict)
        for f in glob.glob(sys.argv[2] + "/bias_*.npz"):
            a, h, i = Path(f).stem[5:].rsplit("_", 2); z = np.load(f); d[a, h][int(i)] = z
        k = d["F", "side"][0]; print("ways", k["ways"].tolist()); way = k["ways"].tolist().index("a tenth")
        order = [n for i in sorted(d["F", "side"]) for n in d["F", "side"][i]["names"].tolist()]; at = [order.index(m["name"]) for m in L]; assert sorted(at) == list(range(253))
        cat = {}
        def get(a, r, h, g):
            if (a, h) not in cat:
                cat[a, h] = np.concatenate([d[a, h][i]["bias"][:, way] for i in sorted(d[a, h])], -1)[..., at]
            b = cat[a, h]
            assert b.shape == (3, 1001, 253), b.shape
            return b[r] @ W[g]
        new = drops(get, {"F - FV": ("F", "FV"), "FF - FV": ("FF", "FV")}, {"both scans": ["side"], "one scan": ["T1", "FLAIR"]})
        saved = json.loads((H.parent / "stage376/back/result.json").read_text())["answers"]
        far = 0
        for k, v in new.items():
            a, s, g = k.split("; "); w = saved.get(f"{a}; {s}; bias; {g}")
            if w: far = max(far, np.abs(np.array(v) - w).max())
            else: print("no saved answer for", k)
        print("largest distance from stage 376's saved answers:", far)
    else:
        G = json.loads(Path(sys.argv[2]).read_text())
        hows = {"both scans": ["side"]}
        if all(f"{a}_{r}_{h}" in G for a in ("Rc", "Rc+Rc", "Rc+S") for r in range(3) for h in ("T1", "FLAIR")): hows |= {"one scan": ["T1", "FLAIR"]}
        out = drops(lambda a, r, h, g: np.array(G[f"{a}_{r}_{h}"][g]), {"ours - ours+S": ("Rc", "Rc+S"), "second copy - ours+S": ("Rc+Rc", "Rc+S")}, hows)
        for k, v in out.items(): print(k, "%.4f [%.4f, %.4f]" % tuple(v))
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
