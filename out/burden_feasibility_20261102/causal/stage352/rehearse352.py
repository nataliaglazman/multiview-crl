"""Stage 352: the scoring's whole path (parts, join, rules) on world331's made-up people, with few studies. No real data.   python rehearse352.py FOLDER"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import adni_anchors as A
import bias304 as F
import graph331 as G
import one352 as O
import score281 as S
import score305 as R
import world331 as W

root = Path(sys.argv[1])
adni = W.make(root)
F.K = 8
G.STUDIES, G.SUBSETS, G.PICKS, G.PICK_STUDIES = 40, 20, 5, 10
O.CONTROL, O.FLOOR = 0.15, 0.35
measures = [x for x in W.NAMES if x.endswith("SV")][:11]
measures = measures + [x for x in ("ST128SV",) if x not in measures]
(root / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in measures]}))
rest = {k: "" for k in ("bank2", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs")}
# the region autoencoder: made-up region exports of 32 units, joined by regions_cmd itself (a different file for each of the three steps); its values are the made-up regional code's
wide = np.random.default_rng(352)  # the made-up codes are narrower than the real ones: made up to 512 numbers, the rest faint noise
source = {}
for s in S.SEEDS:
    with np.load(adni / f"stage305/joined/{R.ER}_s{s}.npz") as d:
        x = {k: d[k] for k in d.files}
    for k in (f"code_{y}" for y in R.SPLITS):
        x[k] = np.concatenate([x[k], 1e-3 * wide.standard_normal((*x[k].shape[:2], 512 - x[k].shape[2]))], 2).astype(np.float32)
    np.savez(root / f"wide_s{s}.npz", **x)
    source[s] = x
folder, curve = adni / "stage352/exports", adni / "stage352/curves"
folder.mkdir(parents=True), curve.mkdir(parents=True)
stops = {}
for i, g in enumerate(O.REGIONS):
    stops[g] = {"own": 2000 * (1 + i % 5), "partner": 12000 + 2000 * (i % 4)}
    for step, s in ((stops[g]["own"], 1), (stops[g]["partner"], 42), (O.END, 2)):
        d = source[s]
        np.savez(folder / f"{O.RUN.format(g=g)}_step{step:05d}.npz", **{f"code_{x}": d[f"code_{x}"][:, :, 32 * i : 32 * i + 32] for x in R.SPLITS}, **{f"ids_{x}": d[f"ids_{x}"] for x in R.SPLITS},
                 meta=json.dumps({"step": step, "run": f"runs/{O.RUN.format(g=g)}", "bank": "adni/bank_n4_192"}))
    (curve / f"{g}_s42.json").write_text(json.dumps({"region": g, "seed": 42, **stops[g], "lowest": 0.3, "curve": {str(k): 0.4 for k in range(0, 20001, 2000)}, "training": {"first": 1, "last": 0.3}, "start": [3.0, 3.0]}))
O.regions_cmd(Namespace(adni=str(adni)))
for kind, s in (("Ap", 42), ("Ao", 1), ("Ae", 2)):  # the join returns exactly the code that was cut into regions
    with np.load(adni / f"stage352/joined/{kind}_s42.npz") as d:
        assert all(np.array_equal(d[f"code_{x}"], source[s][f"code_{x}"].astype(np.float32)) and np.array_equal(d[f"ids_{x}"], source[s][f"ids_{x}"]) for x in R.SPLITS), kind
bad = folder / f"{O.RUN.format(g='g03')}_step{stops['g03']['own']:05d}.npz"  # an export with another step inside is refused
keep = bad.read_bytes()
bad.write_bytes((folder / f"{O.RUN.format(g='g03')}_step20000.npz").read_bytes())
try:
    O.regions_cmd(Namespace(adni=str(adni)))
    raise AssertionError("a wrong step was accepted")
except SystemExit as e:
    print("refused:", str(e)[:120])
bad.write_bytes(keep)
O.regions_cmd(Namespace(adni=str(adni)))

paths = S.code_paths(adni)[0]
con, auto, reg = ([paths[f"Rstop_s{s}"] for s in S.SEEDS], [paths[f"ae512_s{s}"] for s in S.SEEDS], [root / f"wide_s{s}.npz" for s in S.SEEDS])
where = {"F16": reg, "R1": con, "P1t": auto, "P1": auto, "P1e": auto}
new = {k: [adni / f"stage352/joined/{k}_s42.npz"] for k in O.NEW}


def codes(_adni, kind):
    files = where.get(kind) or new["Ap" if kind == O.SHUFFLED else kind]
    kind = "Ap" if kind == O.SHUFFLED else kind
    return A.representations({f"{kind}_s{s}": str(f) for s, f in zip((42, 1, 2), files)}, {}, [], None)


O.codes = codes
parts = {x: adni / x / "parts" for x in ("stage352", "stage328", "stage331", "stage339", "stage344")}
for x in parts.values():
    x.mkdir(parents=True, exist_ok=True)
original = G.load


def run(out, test, kind, how, chunk):
    G.load = original
    a = Namespace(out=str(out), kind=kind, how=how, chunk=chunk, measures=str(root / "measures.json"), adni=str(adni), **rest)
    (O.bias_cmd if test == "bias" else O.graph_cmd)(a)


with W.tables():
    for t, k, h, c in O.PARTS:
        run(parts["stage352"] / f"{O.name_of(t, k, h, c)}.npz", t, k, h, c)
    for k in O.SAVED:
        for h in O.HOWS:
            for i in range(O.CHUNKS):
                run(parts[O.SAVED[k]] / f"bias_{k}_{h}_{i}of6.npz", "bias", k, h, f"{i}/6")
        for h in G.HOWS:
            run(parts[O.SAVED_GRAPH[k]] / f"graph_{k}_{h}_0of1.npz", "graph", k, h, "0/1")
(parts["stage331"] / "both_true.npz").write_bytes((parts["stage352"] / "graph_true_both_0of1.npz").read_bytes())
O.join(Namespace(out=str(root / "result.json"), parts=str(parts["stage352"]), adni=str(adni), measures=str(root / "measures.json")))
O.rule(root / "result.json", root / "rule.txt")
d = json.loads((root / "result.json").read_text())
get = lambda ask, y="bias", scans="both scans", step=O.MAIN: d["answers"][f"{step}; {y}; {scans}; {ask}"]
a, b, c = O.ASK
# at the partner's step the region autoencoder IS the region contrastive code of the same seed here: (b) is exactly 0; (c) = (contrastive minus autoencoder's gain) = whole AE minus whole contrastive
for y in O.SIGN:
    for x in O.SCANS:
        assert np.allclose(get(b, y, x), 0, atol=1e-9), (y, x)
        assert np.isclose(get(c, y, x)[0], -get("contrastive is better on the whole brain", y, x)[0], atol=1e-9), (y, x)
        assert np.isclose(get(a, y, x)[0], get("regions help contrastive", y, x)[0] - get(c, y, x)[0], atol=1e-9)
# a hand count of one gap from the part files, with seed 42 looked up by its label
j, z = O.M.WAYS.index(O.M.GENTLE), {}
for k, folder in (("Ap", parts["stage352"]), ("P1t", parts["stage328"])):
    rows = []
    for f in sorted(folder.glob(f"bias_{k}_side_*of6.npz")):
        q = np.load(f)
        rows.append(q["bias"][q["labels"].astype(str).tolist().index(f"{k}_s42"), j, 0])
    z[k] = np.concatenate(rows).mean()
assert abs(z["P1t"] - z["Ap"] - get(a)[0]) < 1e-12
# the borders of the words, and steps that disagree
for v, w in (((0.02, 0.001, 0.04), "COUNTS"), ((0.02, 0, 0.04), "UNCLEAR"), ((0.019, 0.001, 0.04), "UNCLEAR"), ((0.01, 0.001, 0.0199), "NO DIFFERENCE"), ((-0.03, -0.05, -0.01), "COUNTS, THE OTHER WAY"),
             ((0, -0.02, 0.01), "UNCLEAR")):
    assert O.word(v, 0.02) == w, (v, w)
assert O.together(["COUNTS"] * 3) == "COUNTS" and "NO CLAIM" in O.together(["COUNTS", "UNCLEAR", "COUNTS"]) and "NO CLAIM" in O.together(["COUNTS", "COUNTS, THE OTHER WAY", "COUNTS"])
# each gate stops the reading; late training is named
for change in (lambda x: x["gate"].update({"bias R1 side": 1e-3}), lambda x: x["control"].update({"side": 0.0}), lambda x: x["control"].update({"graph": 0.5}), lambda x: x["curves"]["g04"].update({"start": [3.0, 3.1]})):
    bad = json.loads((root / "result.json").read_text())
    change(bad)
    (root / "bad.json").write_text(json.dumps(bad))
    O.rule(root / "bad.json", root / "bad.txt")
    assert "NOTHING IS READ" in (root / "bad.txt").read_text() and "MAIN" not in (root / "bad.txt").read_text()
assert "NOTHING IS READ" not in (root / "rule.txt").read_text() and "LOWER BOUND" not in (root / "rule.txt").read_text()
print("REHEARSAL DONE")
