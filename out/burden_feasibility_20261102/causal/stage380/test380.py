"""Stage 380: words, checks and the second program on made-up numbers; run in the rehearsal's checkout. First argument: its adni/stage380 folder."""
import contextlib
import copy
import io
import json
import sys
from argparse import Namespace
from pathlib import Path

import refit380 as Q
import rest380 as R

w = Path(sys.argv[1])
for v in ((.03, .01, .05), (-.03, -.05, -.01), (.02, .001, .05), (.015, .005, .019), (.015, .005, .025), (-.012, -.03, -.001), (.03, -.001, .06), (.0, -.03, .01), (.0, -.0199, .0199), (.0, -.02, .01)):
    assert R.X.word(v, R.LINE) == Q.called(v), v
c = json.loads((w / "checks.json").read_text())
assert all(R.passed(c).values())
key = "other people's code, gain"
changes = {"1": lambda q: q.update(files=3), "2": lambda q: q.update({"nothing adjusted": 2e-9}), "3": lambda q: q.update({"code again": 2e-5}), "4": lambda q: q["patterns again"].update(T1=2e-6), "4b": lambda q: q["patterns again"].pop("side"),
           "5": lambda q: q.update({"reader without a code": 2e-9}), "6": lambda q: q["best read from its list"].update(B=[.996, "x"]), "7": lambda q: q.update({key: [[.031, -.01, .05]] * 5}), "7b": lambda q: q[key].pop()}
for name, change in changes.items():
    q = copy.deepcopy(c)
    change(q)
    bad = [k for k, ok in R.passed(q).items() if not ok]
    assert len(bad) == 1 and bad[0][0] == name[0], (name, bad)
    (w / "bad_checks.json").write_text(json.dumps(q))
    with contextlib.redirect_stdout(io.StringIO()):
        assert R.rule_cmd(Namespace(result=str(w / "result.json"), checks=str(w / "bad_checks.json"), again=str(w / "again.json"), out=str(w / "bad.txt"))) is False
    assert "MAIN" not in (w / "bad.txt").read_text()
a = json.loads((w / "again.json").read_text())
(w / "bad_again.json").write_text(json.dumps({**a, "agrees": False}))
with contextlib.redirect_stdout(io.StringIO()):
    assert R.rule_cmd(Namespace(result=str(w / "result.json"), checks=str(w / "checks.json"), again=str(w / "bad_again.json"), out=str(w / "bad.txt"))) is False
assert "MAIN" not in (w / "bad.txt").read_text()
d0 = json.loads((w / "result.json").read_text())
for change in (lambda d: d["answers"]["list B + our code against list B; bias; families alike"].__setitem__(1, 9.), lambda d: d["patterns"]["one scan; bias; 253, families alike"]["gap"].__setitem__(0, 9.), lambda d: d["words"].update({"both scans": "x"})):
    d = copy.deepcopy(d0)
    change(d)
    (w / "bad_result.json").write_text(json.dumps(d))
    with contextlib.redirect_stdout(io.StringIO()):
        assert Q.compare_cmd(Namespace(fits=str(w / "fits"), parts=str(w / "parts"), saved=str(w.parent / "stage371/parts"), result=str(w / "bad_result.json"), out=str(w / "bad_again2.json"))) is False
# the averages, by hand
g = {x["name"]: x["family"] for x in R.LIST}
v = R.value(w / "parts", "list", "A")
by = [[v["bias"][0, 0, j] for j, n in enumerate(R.NAMES) if g[n] == f] for f in R.X.FAMILIES]
assert abs(sum(sum(b) / len(b) for b in by) / 4 - d0["values"]["list A; bias; families alike"][0]) < 1e-12 and [len(b) for b in by] == [41, 68, 68, 68]
print("TEST DONE")
