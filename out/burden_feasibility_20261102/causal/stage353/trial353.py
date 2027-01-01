"""Stage 353: the scoring path (parts, join, rules, recount) on world331's made-up people, after stage 344's own trial has made its saved parts and result. No real data.
   python trial353.py FOLDER"""
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

root, H = Path(sys.argv[1]), Path(__file__).resolve().parent
got = subprocess.run([sys.executable, str(H.parent / "stage344/trial344.py"), str(root)], capture_output=True, text=True)
assert "TRIAL DONE" in got.stdout, got.stdout[-500:] + got.stderr[-1500:]
import adni_anchors as A
import bias304 as F
import fair353 as T
import graph331 as G
import score281 as S
import world331 as W

O, adni = T.O, root / "adni"
F.K = 8
G.STUDIES, G.SUBSETS, G.PICKS, G.PICK_STUDIES = 40, 20, 5, 10
O.CONTROL, O.FLOOR = 0.1, 0.3
(adni / "stage344/result.json").write_text((root / "result.json").read_text())
rest = {x: "" for x in ("bank2", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs")}
paths = S.code_paths(adni)[0]
con, auto, reg = ([paths[f"Rstop_s{s}"] for s in S.SEEDS], [paths[f"ae512_s{s}"] for s in S.SEEDS], [adni / f"stage305/joined/{W.SC.ER}_s{s}.npz" for s in S.SEEDS])
where = {"T40": reg, "T30": auto, "T20": con, "R1": con, "P1t": auto}
O.codes = lambda _a, kind: A.representations({f"{kind}_{i}": str(f) for i, f in enumerate(where["T40" if kind == O.SHUFFLED else kind])}, {}, [], None)
mine = adni / "stage353"
for x in ("parts", "curves"):
    (mine / x).mkdir(parents=True)
load = G.load
with W.tables():
    for t, k, h, c in T.PARTS:
        G.load = load
        a = Namespace(out=str(mine / "parts" / f"{O.name_of(t, k, h, c)}.npz"), kind=k, how=h, chunk=c, measures=str(root / "measures.json"), adni=str(adni), **rest)
        (O.bias_cmd if t == "bias" else O.graph_cmd)(a)
for s in O.SEEDS:
    (mine / f"curves/final_s{s}.json").write_text(json.dumps({"arm": "B", "seed": int(s), "curve": {"0": 1.0, "10000": 0.3, "40000": 0.4}, "training": {"first": 0.7, "last": 0.2}, "start": [1.0, 1.001]}))
(mine / "choice.json").write_text(json.dumps({"choice": "B", "score": {"A": 0.3, "B": 0.4, "C": 0.3}, "scans": {k: {"one scan": 0.3, "both scans": 0.4} for k in "ABC"}, "people": [710, 180]}))
T.join(Namespace(out=str(root / "result353.json"), parts=str(mine / "parts"), adni=str(adni), measures=str(root / "measures.json")))
T.rule(root / "result353.json", root / "rule353.txt")
d = json.loads((root / "result353.json").read_text())
assert "NOTHING IS READ" not in (root / "rule353.txt").read_text()
for scans in O.SCANS:
    for y in ("reading", "bias", "graph"):
        assert np.allclose(d["answers"][f"{scans}; {y}; {T.AT[20000]}"], 0) and np.allclose(d["answers"][f"{scans}; {y}; {T.AT[30000]}"], d["answers"][f"{scans}; {y}; {T.BEFORE}"])
        assert T.kindest(d, scans, y)[1][0] == min(d["answers"][f"{scans}; {y}; {w}"][0] for w in T.AT.values())
assert abs(d["answers"][f"both scans; reading; {T.MAIN}"][0]) > 0.01
second = lambda f, r: subprocess.run([sys.executable, str(H / "recount353.py"), str(f), "--rule", str(r), "--adni", str(adni), "--parts", str(mine / "parts"), "--gentle", O.M.GENTLE], capture_output=True, text=True)
got = second(root / "result353.json", root / "rule353.txt")
print(got.stdout, got.stderr[-2000:])
assert got.returncode == 0 and "RECOUNT AGREES" in got.stdout
bad = json.loads((root / "result353.json").read_text())
bad["answers"][f"one scan; graph; {T.MAIN}"][2] += 1e-4
(root / "bad.json").write_text(json.dumps(bad))
assert second(root / "bad.json", root / "rule353.txt").returncode == 1
text = (root / "rule353.txt").read_text()
(root / "bad.txt").write_text(text.replace("kindest step", "kindest  step", 1))
assert second(root / "result353.json", root / "bad.txt").returncode == 1
# the words of the generous check
for at40, at30, want in (((0.02, 0.01, 0.03), (0.015, 0.001, 0.03), ("REAL, better", 30000, "REAL, better", "ROBUST")), ((0.02, 0.01, 0.03), (0.005, -0.01, 0.03), ("REAL, better", 30000, "CANNOT TELL", "NOT ROBUST")),
                         ((0.005, -0.01, 0.02), (0.03, 0.01, 0.04), ("CANNOT TELL", 40000, "CANNOT TELL", ""))):
    e = {"answers": {f"one scan; reading; {T.AT[40000]}": at40, f"one scan; reading; {T.AT[30000]}": at30, f"one scan; reading; {T.AT[20000]}": (0.05, 0.04, 0.06)}}
    w, t, v, u, note = T.verdict(e, "one scan", "reading")
    assert (w, t, u, note) == want, (w, t, u, note)
# each gate stops the reading
for change in (lambda x: x["gate"].update({"bias R1 side": 1e-3}), lambda x: x["gate"].update({"stage 344's answer": 1e-6}), lambda x: x["control"].update({"shuffled": 0.0}), lambda x: x["control"].update({"shuffled graph": 0.5}),
               lambda x: x["curves"]["2"]["training"].update({"last": 0.6}), lambda x: x["curves"]["1"].update({"start": [1.0, 1.01]}), lambda x: x["curves"]["1"].update({"arm": "A"})):
    bad = json.loads((root / "result353.json").read_text())
    change(bad)
    (root / "bad.json").write_text(json.dumps(bad))
    T.rule(root / "bad.json", root / "bad.txt")
    assert "NOTHING IS READ" in (root / "bad.txt").read_text() and "MAIN" not in (root / "bad.txt").read_text()
print("TRIAL DONE")
