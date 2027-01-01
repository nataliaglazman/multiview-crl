"""Stage 344: the whole path (parts, join, rules, recount) on world331's made-up people, with few studies. No real data.   python trial344.py FOLDER"""
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import bias304 as F
import fair344 as O
import graph331 as G
import one339 as N
import world331 as W

root = Path(sys.argv[1])
adni = W.make(root)
F.K = 8
G.STUDIES, G.SUBSETS, G.PICKS, G.PICK_STUDIES = 40, 20, 5, 10
O.CONTROL, O.FLOOR = 0.1, 0.3
measures = [x for x in W.NAMES if x.endswith("SV")][:11]
measures = measures + [x for x in ("ST128SV",) if x not in measures]
(root / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in measures]}))
rest = {"bank2": "", "anchors": "", "freesurfer": "", "manifest": "", "demographics": "", "apoe": "", "plasma": "", "mmse": "", "tables146": "", "tables173": "", "ashs": ""}
import adni_anchors as A
import score281 as S

# contrastive codes: the made-up 2 mm contrastive ones; every autoencoder: the made-up autoencoder; the best step of S and Q: the regional codes, to have a gap
paths = S.code_paths(adni)[0]
con, auto, reg = ([paths[f"Rstop_s{s}"] for s in S.SEEDS], [paths[f"ae512_s{s}"] for s in S.SEEDS], [adni / f"stage305/joined/{W.SC.ER}_s{s}.npz" for s in S.SEEDS])
where = {"Se": con, "R1e": con, "R1": con, "S": reg, "Qe": auto, "P1e": auto, "P1": auto, "P1t": auto, "Qt": auto, "Q": reg}


def codes(_adni, kind):
    return A.representations({f"{kind}_{i}": str(f) for i, f in enumerate(where["Qe" if kind == O.SHUFFLED else kind])}, {}, [], None)


O.codes = codes
parts, s328, s331, s339, curves = (adni / x for x in ("stage344/parts", "stage328/parts", "stage331/parts", "stage339/parts", "stage344/curves"))
for x in (parts, s328, s331, s339, curves):
    x.mkdir(parents=True, exist_ok=True)


def run(out, test, kind, how, chunk):
    a = Namespace(out=str(out), kind=kind, how=how, chunk=chunk, measures=str(root / "measures.json"), adni=str(adni), **rest)
    (O.bias_cmd if test == "bias" else O.graph_cmd)(a)


original = G.load
with W.tables():
    for t, k, h, c in O.PARTS:
        G.load = original
        run(parts / f"{O.name_of(t, k, h, c)}.npz", t, k, h, c)
    for k in ("R1", "P1", "P1t"):
        for h in O.HOWS:
            for i in range(6):
                run(s328 / f"bias_{k}_{h}_{i}of6.npz", "bias", k, h, f"{i}/6")
        for h in G.HOWS:
            G.load = original
            run(s339 / f"{O.name_of('graph', k, h, '0/1')}.npz", "graph", k, h, "0/1")
for k in ("true", "A"):
    (s331 / f"both_{k}.npz").write_bytes((parts / f"graph_{k}_both_0of1.npz").read_bytes())
for s in O.SEEDS:
    (curves / f"s{s}.json").write_text(json.dumps({"seed": int(s), "stop": 4000, "lowest": 0.33, "curve": {}, "training": {"first": 1.0, "last": 0.3}, "start": [1.0, 1.0]}))
O.join(Namespace(out=str(root / "result.json"), parts=str(parts), adni=str(adni), measures=str(root / "measures.json")))
O.rule(root / "result.json", root / "rule.txt")
d = json.loads((root / "result.json").read_text())
end = lambda y, what, scans="both scans": d["answers"][f"{O.MAIN}; {scans}; {y}; {what}"]
# the same codes at both sizes: exactly nothing between them, and the same lead
for scans in O.SCANS:
    for y in ("reading", "bias", "graph"):
        assert np.allclose(end(y, "what 1 mm adds to contrastive", scans), 0) and np.allclose(end(y, "how much larger its lead is at 1 mm", scans), 0)
        assert end(y, "contrastive's lead at 2 mm", scans) == end(y, "contrastive's lead at 1 mm", scans)
at_best = d["answers"][f"contrastive's best step; both scans; reading; contrastive's lead at 2 mm"]
assert at_best[0] != 0 and at_best[1] < at_best[2]
assert "NOTHING IS READ" not in (root / "rule.txt").read_text()
# the second program agrees, and notices a changed number
second = lambda f: subprocess.run([sys.executable, str(Path(__file__).with_name("recount344.py")), str(f), "--adni", str(adni), "--parts", str(parts), "--gentle", O.M.GENTLE], capture_output=True, text=True)
got = second(root / "result.json")
print(got.stdout, got.stderr[-2000:])
assert got.returncode == 0 and "RECOUNT AGREES" in got.stdout
key = f"{O.MAIN}; one scan; graph; contrastive's lead at 2 mm"
bad = json.loads((root / "result.json").read_text())
bad["answers"][key][2] += 1e-4
(root / "bad.json").write_text(json.dumps(bad))
assert second(root / "bad.json").returncode == 1
# the borders of the words
for v, line, w in (((0.01, 0.001, 0.02), 0.01, "REAL, better"), ((0.01, 0, 0.02), 0.01, "CANNOT TELL"), ((0.009, 0.001, 0.02), 0.01, "CANNOT TELL"), ((0.005, 0.001, 0.0099), 0.01, "NO DIFFERENCE THAT COUNTS"),
                   ((-0.06, -0.1, -0.01), 0.05, "REAL, worse"), ((0, -0.05, 0.01), 0.05, "CANNOT TELL")):
    assert O.word(v, line) == w, (v, w)
# each gate stops the reading
for change in (lambda x: x["gate"].update({"bias R1 side": 1e-3}), lambda x: x["control"].update({"shuffled": 0.0}), lambda x: x["control"].update({"shuffled graph": 0.5}),
               lambda x: x["curves"]["1"].update({"lowest": 0.4}), lambda x: x["curves"]["2"]["training"].update({"last": 0.6})):
    bad = json.loads((root / "result.json").read_text())
    change(bad)
    (root / "bad.json").write_text(json.dumps(bad))
    O.rule(root / "bad.json", root / "bad.txt")
    assert "NOTHING IS READ" in (root / "bad.txt").read_text() and "AT THE END" not in (root / "bad.txt").read_text()
print("TRIAL DONE")
