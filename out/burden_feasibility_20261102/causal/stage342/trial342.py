"""Stage 342: own342.py end to end on stage 331's made-up people. No real data.   python trial342.py FOLDER"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import adni_anchors as A
import one339 as O
import own342 as N
import score281 as S
import world331 as W

root = Path(sys.argv[1])
adni = W.make(root)
measures = [x for x in W.NAMES if x.endswith("SV")][:10]
(root / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in measures]}))
files = {f"F16_s{s}": str(adni / f"stage305/joined/{W.SC.ER}_s{s}.npz") for s in S.SEEDS}
O.load = lambda _adni, kind: A.representations(files, {}, [], None)
N.UNITS = u = O.load(None, "F16")[0]["F16_s42"][1] // N.REGIONS  # the made-up codes are narrower
S.clinical_labels = lambda a, people, train: ({s: {"age": 60.0 + i % 30} for i, s in enumerate(people) if i % 50}, None, None, None)
with W.tables():
    N.run(Namespace(out=str(root / "result.json"), adni=str(adni), measures=str(root / "measures.json"), workers=4))
N.rule(Namespace(out_json=str(root / "result.json"), out=str(root / "rule.txt")))
d = json.loads((root / "result.json").read_text())
assert d["sets"]["F16; side"]["K"] == d["sets"]["E; side"]["K"], "the same files must give the same answer"
# the units belong to their regions: a hand cut of region 5, FLAIR
rep = A.representations(files, {}, [], None)[0]["F16_s42"]
assert np.array_equal(N.by_region(rep, "side")[:, 5, u:], rep[4][1][:, 5 * u : 6 * u])
d["shuffled"][1] = 0.05
(root / "bad.json").write_text(json.dumps(d))
N.rule(Namespace(out_json=str(root / "bad.json"), out=str(root / "bad.txt")))
assert "NOTHING IS READ" in (root / "bad.txt").read_text() and "K" not in (root / "bad.txt").read_text().replace("CHECK", "")
print("TRIAL DONE")
