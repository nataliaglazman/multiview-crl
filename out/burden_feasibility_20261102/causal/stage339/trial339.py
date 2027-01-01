"""Stage 339: the whole path (parts, join, rules) on world331's made-up people, with few studies. No real data.   python trial339.py FOLDER [PROCS]"""
import json
import sys
from argparse import Namespace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import adni_anchors as A
import bias304 as F
import graph331 as G
import one339 as O
import score281 as S
import world331 as W

root = Path(sys.argv[1])
adni = root / "adni" if (root / "result.json").exists() else W.make(root)
F.K = 8
G.STUDIES, G.SUBSETS, G.PICKS, G.PICK_STUDIES = 40, 20, 5, 10
O.CONTROL = 0.1
measures = [x for x in W.NAMES if x.endswith("SV")][:11]
measures = measures + [x for x in ("ST128SV",) if x not in measures]
(root / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in measures]}))
rest = {k: "" for k in ("bank2", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs")}
# regions: the made-up regional codes; the 1 mm whole-brain codes: the made-up 2 mm ones, the autoencoder twice
code = S.code_paths(adni)[0]
where = {"F16": [adni / f"stage305/joined/{W.SC.ER}_s{s}.npz" for s in S.SEEDS], "R1": [code[f"Rstop_s{s}"] for s in S.SEEDS], "P1": [code[f"ae512_s{s}"] for s in S.SEEDS]}
where["P1t"], where["B16"] = where["P1"], where["F16"][:1]
O.load = lambda _adni, kind: A.representations({f"{kind}_{i}": str(f) for i, f in enumerate(where[kind])}, {}, [], None)
parts, s328, s331, s323, s323c = (adni / x / "parts" for x in ("stage339", "stage328", "stage331", "stage323", "stage323c"))
for x in (parts, s328, s331, s323, s323c):
    x.mkdir(parents=True, exist_ok=True)
for x in () if (root / "result.json").exists() else s323.glob("*.npz"):
    x.unlink()
original = G.load


def run(job):
    out, test, kind, how, chunk = job
    G.load = original
    a = Namespace(out=str(out), kind=kind, how=how, chunk=chunk, measures=str(root / "measures.json"), adni=str(adni), **rest)
    (O.bias_cmd if test == "bias" else O.graph_cmd)(a)


jobs = [(parts / f"{O.name_of(t, k, h, c)}.npz", t, k, h, c) for t, k, h, c in O.PARTS]
jobs += [(s328 / f"bias_{k}_{h}_{i}of6.npz", "bias", k, h, f"{i}/6") for k, h in [(k, h) for k in ("R1", "P1", "P1t") for h in ("T1", "FLAIR", "side")] + [("R1", "average")] for i in range(6)]
jobs += [(folder / f"best_{name}_E_0_{i}of6.npz", "bias", "F16", h, f"{i}/6") for h, folder, name in (("T1", s323c, "T1"), ("FLAIR", s323c, "FLAIR"), ("side", s323, "both")) for i in range(6)]
if not (root / "result.json").exists():
    with W.tables(), get_context("fork").Pool(int(sys.argv[2])) as pool:
        pool.map(run, jobs, chunksize=1)
    for k in ("true", "A"):
        (s331 / f"both_{k}.npz").write_bytes((parts / f"graph_{k}_both_0of1.npz").read_bytes())
    O.join(Namespace(out=str(root / "result.json"), parts=str(parts), adni=str(adni), measures=str(root / "measures.json")))
    O.rule(root / "result.json", root / "rule.txt")
d = json.loads((root / "result.json").read_text())
# regions against themselves (stand-in for the 2 mm ones) must give 0
assert np.abs(d["bias"][f"F16; E; both scans; 84 measures; {O.M.GENTLE}"]["delta"]).max() < 1e-9
# a hand count of one gap from the part files
j, z = O.M.WAYS.index(O.M.GENTLE), {}
for k, folder in (("F16", parts), ("R1", s328)):
    rows = [np.load(f)["bias"][:, j, 0] for f in sorted(folder.glob(f"bias_{k}_side_*of6.npz"))]
    z[k] = np.median(np.concatenate(rows, 1).mean(1))
assert abs(z["R1"] - z["F16"] - d["bias"][f"F16; R1; both scans; 84 measures; {O.M.GENTLE}"]["delta"][0]) < 1e-12
# the borders of the words
for v, w in (((0.02, 0.001, 0.04), "real difference: less bias"), ((0.02, 0, 0.04), "cannot tell"), ((0.019, 0.001, 0.04), "cannot tell"), ((0.01, 0.001, 0.0199), "no difference that counts"),
             ((-0.03, -0.05, -0.01), "real difference: more bias"), ((0, -0.02, 0.01), "cannot tell")):
    assert O.word({"delta": v}) == w, (v, w)
# a changed saved number stops the reading
d["gate"]["bias R1 side"] = 1e-3
(root / "bad.json").write_text(json.dumps(d))
O.rule(root / "bad.json", root / "bad.txt")
assert "NOTHING IS READ" in (root / "bad.txt").read_text() and "CAUSAL GRAPH" not in (root / "bad.txt").read_text()
print("TRIAL DONE")
