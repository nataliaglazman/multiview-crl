"""The test that would have caught why448.py's mistake: made-up people whose rows in the whole table are not their places in the cohort, in another order, with fewer people in FreeSurfer's list than in the codes; and lesions that show in T1 only.   (run by trial_why448.sh)"""
import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import inner448 as I
import numpy as np
import parcels446 as P
import why448
import why448b as W

a = argparse.Namespace(o=Path(sys.argv[1]), adni=Path(sys.argv[2]), jobs=1)
I.ready(a)
P.K_SCAN = I.SCAN
D, d, r = P.D, P.D.d, np.random.default_rng(0)
n = len(d.rows)
at = [c["name"] for c in json.loads((Path(W.__file__).resolve().parents[1] / "stage371/measures371.json").read_text())["measures"]].index("ST128SV")
places = [k for k, v in vars(d).items() if isinstance(v, np.ndarray) and len(v) == n and k not in ("fs_rows", "fs_y")]
if len(d.fs_rows) == n:
    raise SystemExit("the made-up FreeSurfer list must be shorter than the cohort")

# made-up codes: every parcel shows a common anatomy in both scans; T1 also shows the lesions
lesion = np.full(d.rows.max() + 1, 0.0)
lesion[d.fs_rows] = d.fs_y[:, at]
lesion = lesion[d.rows]
some = np.isin(d.rows, d.fs_rows)
lesion = np.where(some, (lesion - lesion[some].mean()) / lesion[some].std(), r.standard_normal(n))
common = r.standard_normal((n, 4))
code = np.array([[common + .8 * r.standard_normal((n, 4)) for _ in range(P.G)] for _ in (0, 1)])
code[0] += 1.2 * lesion[None, :, None] * np.array([1, .8, .6, .4])
D.code["made"] = {f"main|{I.SCAN}": code}
truth = {int(row): float(v) for row, v in zip(d.fs_rows, d.fs_y[:, at])}


def right(e, y):
    return all((np.isnan(v) and int(row) not in truth_of(e)) or v == truth_of(e).get(int(row)) for row, v in zip(e.rows, y))


def truth_of(e):
    return {int(row): float(v) for row, v in zip(e.fs_rows, e.fs_y[:, at])}


assert right(d, W.lesions(d))
names, one, _, people = W.one("made", 30)
i = {t: names.index(f"people with FreeSurfer, {t}") for t in ("as it is", "without lesion load", "without other people's lesion load")}
part = {t: round(float(one[j, 0, 0]), 3) for t, j in i.items()}
assert part["as it is"] > .1 and part["without lesion load"] < part["as it is"] / 3 and part["without other people's lesion load"] > .8 * part["as it is"], part

# the same people in another order, with other row numbers, one in five of FreeSurfer's rows gone
turn, e = r.permutation(n), deepcopy(d)
new = r.permutation(20 * int(max(d.rows.max(), d.fs_rows.max()) + 1))  # new row numbers, in no order
for k in places:
    setattr(e, k, getattr(d, k)[turn])
e.rows = new[e.rows]
keep = np.sort(r.permutation(len(d.fs_rows))[: round(.8 * len(d.fs_rows))])
rows, y = new[d.fs_rows[keep]], d.fs_y[keep]
order = np.argsort(rows)
e.fs_rows, e.fs_y = rows[order], y[order]
e.fs = np.isin(e.rows, e.fs_rows)
D.d, D.code["made"] = e, {f"main|{I.SCAN}": code[:, :, turn]}
assert not np.array_equal(e.rows, np.sort(e.rows)) and right(e, W.lesions(e))
again, two, _, _ = W.one("made", 2)
assert abs(two[0, 0, 0] - one[0, 0, 0]) < 1e-9, "the order of people changes the answer"
moved = {t: round(float(two[j, 0, 0]), 3) for t, j in i.items()}
assert moved["without lesion load"] < moved["as it is"] / 3 and moved["without other people's lesion load"] > .8 * moved["as it is"], moved
use = np.flatnonzero(e.fs)[:50]
assert np.array_equal(np.argsort(I.B.drivers(e, use, [at])[:, 0]), np.argsort(W.lesions(e)[use])), "the finished parts' look-up"
try:
    _, old, _, _ = why448.one("made", 0)
    bad = float(old[why448.one("made", 0)[0].index("people with FreeSurfer, without lesion load"), 0, 0])
    caught = f"the old program gives {bad:.3f} without lesion load"
    assert bad > moved["without lesion load"] + .05
except IndexError as x:
    caught = f"the old program stops: {x}"
print("TEST PASSED", people, part, moved, "|", caught)
