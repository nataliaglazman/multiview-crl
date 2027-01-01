"""beside_pilot.py score, start to end on made-up people whose tables stand in for ADNI's.   python test_beside.py"""
import json, sys, tempfile
from argparse import Namespace
from pathlib import Path
from unittest import mock
import numpy as np
import adni_anchors as A, both304 as B, beside_pilot as X
r = np.random.default_rng(0); N, OLD = 420, 300
left = r.standard_normal((N, 8)); right = .7 * left + np.sqrt(1 - .49) * r.standard_normal((N, 8)); y = np.empty((N, 16)); y[:, ::2], y[:, 1::2] = left, right
mix = {}
def code(side, units, noise, key): return side @ np.random.default_rng(key).standard_normal((8, units)) + noise * r.standard_normal((N, units))
def make(k):
    arm, s = k.split("_"); s = int(s)
    if arm == "today": return np.hstack([code(left if g in X.LEFT else right if g in X.RIGHT else (left + right) / 2, 32, 6, [g, s]) for g in range(16)])
    shared = (left + right) / 2
    return np.hstack([code(shared if arm == "leftright" else left, 32, 2, [90, s]), code(shared if arm == "leftright" else right, 32, 2, [91, s])])
with tempfile.TemporaryDirectory() as tmp:
    e = Path(tmp) / "stage999/exports"; e.mkdir(parents=True)
    np.savez(e / "usual_s42_last.npz", meta=json.dumps({"step": 20000, "match": {"val": {"T1 left with FLAIR left": .9}}}))
    names = ["other"] + X.MEASURES
    with mock.patch.object(A, "representations", lambda spec, *a: ({k: {h: make(k) for h in ("T1", "FLAIR")} for k in spec}, [np.arange(OLD), np.arange(OLD, N)])), \
         mock.patch.object(B, "table", lambda *a: (names, np.arange(N), np.hstack([y[:, :1], y]), None, 5)), mock.patch.object(B, "block", lambda rep, h: rep[h]):
        X.score(Namespace(adni=tmp, home="stage999", out=f"{tmp}/o.json", anchors=0, freesurfer=0, manifest=0, jobs=4))
    o = json.loads(Path(f"{tmp}/o.json").read_text())
d = o["left minus right, R2"]
assert d["usual alone"]["mean of 8"][0] > d["leftright alone"]["mean of 8"][0] + .2, "a code of what the sides share must lose the difference"
b = o["bias left"]
assert b["nothing adjusted"][0] > .5 > b["usual adjustment"]["usual alone"][0] > 0
c = o["left and right check each other"]["usual"]
assert c["nothing"]["bias"][0] > c["plain"]["bias"][0] and abs(c["corrected"]["bias"][0]) < abs(c["plain"]["bias"][0])
print(json.dumps({"bias": b["usual adjustment"], "difference": {k: d[k]["mean of 8"][0] for k in d if "alone" in k}, "check": {k: c[k]["bias"][0] for k in ("nothing", "plain", "corrected")}, "error": {k: c[k]["error"][0] for k in ("plain", "corrected")}}))
print("BESIDE TEST PASSES")
