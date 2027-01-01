"""Stage 352: checks of part 1's code on short trial runs (400 steps). Reads no outcome measure.   python test_sim352.py TRIAL_FOLDER"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

import incube352 as I
import read352 as X

runs = sorted((Path(sys.argv[1]) / "runs").iterdir())
for run in runs:
    s = int(run.name.rsplit("_s", 1)[1])
    mine, partner = (json.loads((p / "report.json").read_text()) for p in (run, X.D / "runs" / X.R.run_name("a", "rr", s)))
    wrong, apart = X.same_run(mine, partner)
    assert all(w.startswith(("steps", "every", "other eval")) for w in wrong) and len(wrong) == 3, wrong  # a trial is shorter; nothing else differs
    print(f"seed {s}: only the length differs; starts within {apart:.1e} of its partner")
    bad = copy.deepcopy(mine)
    bad["args"]["jitter"] = "3.0"
    assert any(w.startswith("jitter") for w in X.same_run(bad, partner)[0])
    assert any("start" in w for w in X.same_run(mine, json.loads((X.D / "runs" / X.R.run_name("a", "rr", s % 10 + 6 if s != s % 10 + 6 else 15) / "report.json").read_text()))[0])
# the words
assert [X.word(h, True) for h in (0, 2, 3, 4, 5, 10)] == [X.NOT] * 2 + [X.UNCLEAR] * 2 + [X.KEEPS] * 2
assert [X.word(h, False) for h in (2, 3, 5)] == [X.UNDERTRAINED, X.UNCLEAR, X.KEEPS]
# the training check's borders
yard = {"mean scan": 1.0, "8 components": 0.0}
row = lambda late, end, s=6: {"seed": s, "error": {"14000": [late] * 2, "20000": [end] * 2}}
assert I.judge([row(.1, .0999)] * 8 + [row(1, .5)] * 2, yard)["passes"] and not I.judge([row(.1, .0999)] * 7 + [row(1, .5)] * 3, yard)["passes"]
assert not I.judge([row(.1, .05)] * 10, yard)["passes"] and not I.judge([row(.1, .101)] * 10, yard)["passes"] and not I.judge([row(.1, .0999)] * 9, yard)["passes"]
m = X.paired([.5, .4, .6], [.4, .4, .5])
assert np.isclose(m[0], .2 / 3) and m[1] < m[0] < m[2]
print("TEST SIM 352 PASSES")
