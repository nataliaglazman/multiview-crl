"""Tests of rule 4's code, from the repository root: python causal/stage326/test_effect326.py [WORKERS]
1. power326.task equals stage 298's paired_task for the spot (its lost factor), to the last digit.
2. effect326.run on stage 302's codes: with one regional block (stage 302's region arm Rr) it must return stage 302's own fits
   (alone, joined, shuffled, given) for the same seeds and tasks."""

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effect326 as F  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

S302 = HERE.parent / "stage302"
NAME = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{}_20k_s{}.npz"
load = lambda tag, s: np.load(S302 / "bundles" / NAME.format(tag, s), allow_pickle=True)
codes = {}
for s in (6, 7):
    with load("_codebatch_predict0_c11", s) as w, load("_cube_nb1999_codebatch_predict0_c8", s) as r:
        z = w["z_content"].astype(float)
        for view, key in (("T1", "emb_view1"), ("FLAIR", "emb_view2")):
            codes[s, view] = w[key].astype(float), [r[key].astype(float)]
folds = tuple(KFold(5, shuffle=True, random_state=0).split(z))
for task in (0, 1, 57):
    a, b = F.P.task(z, task, folds, F.S8.NAMES.index("spot")), F.S8.paired_task(z, task, folds)
    assert set(a) == set(b) and all(np.allclose(x, y, atol=1e-12, rtol=0) for k in a for x, y in zip(a[k], b[k]))
print("the task is stage 298's for the spot")
with tempfile.TemporaryDirectory() as t:
    report = F.run(z, 3, codes, t, int(sys.argv[1]) if len(sys.argv) > 1 else 4, 6)
    mine = {(r["condition"], r["kind"], r["seed"], r["view"], r["task"]): float(r["error"]) for r in csv.DictReader(open(Path(t) / "fits.csv"))}
ref = json.loads((S302 / "run" / "effect.json").read_text())
stored = {(r["condition"], r["kind"], r["seed"], r["view"], r["task"]): float(r["error"]) for r in csv.DictReader(open(S302 / "run" / "effect_fits.csv"))}
gaps = {k: max(abs(mine[c] - stored[c]) for c in mine if c[1] == k) for k in F.E.KINDS}
print("largest difference from stage 302's stored fits:", {k: f"{g:.1e}" for k, g in gaps.items()}, "over", len(mine), "fits; stage 302's region arm:", ref["units"])
assert max(gaps.values()) < 1e-6 and report["gate"]["passes"] is None
