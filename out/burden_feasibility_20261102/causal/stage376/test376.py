"""Stage 376: words, checks and the recount on made-up numbers; run in the rehearsal's checkout. First argument: its adni/stage376 folder."""
import copy
import json
import sys
from argparse import Namespace
from pathlib import Path

import refit376 as Q
import score376 as X

w = Path(sys.argv[1])
for v, want in (((.03, .01, .05), "less bias"), ((.02, .001, .05), "less bias"), ((.03, 0, .06), "can't tell"), ((.015, .005, .025), "can't tell"), ((.01, .005, .0199), "no gain worth having"), ((-.05, -.08, -.01), "no gain worth having"), ((.001, -.03, .02), "can't tell")):
    assert X.word(v) == Q.called(v) == want, (v, X.word(v), Q.called(v))
c = json.loads((w / "checks.json").read_text())
assert all(X.passed(c).values())
key = "other people's small regions, gain over F seed 42"
for name, change in {"1": lambda q: q.update(files=1), "2": lambda q: q["F repeats stage 371"].update(side=2e-6), "3": lambda q: q["madeup"].update({"signal against a second copy": [.01, .001, .03]}), "3b": lambda q: q["groups"].update(noise=[[v[0] + .02, *v[1:]] for v in q["groups"]["noise"]]), "3c": lambda q: q["groups"]["signal"].__setitem__(0, [.01, .001, .03]),
                     "3d": lambda q: q["groups"]["noise"].__setitem__(slice(0, 2), [[.03, .01, .05]] * 2),
                     "4": lambda q: q[key].update({"both scans": [[.03, .01, .05]] * 2 + [[-.02, -.03, 0]] * 3}), "4b": lambda q: q[key].update({"one scan": [[.011, -.01, .03]] * 5})}.items():
    q = copy.deepcopy(c)
    change(q)
    bad = [k for k, ok in X.passed(q).items() if not ok]
    assert len(bad) == 1 and bad[0][0] == name[0], (name, bad)
    (w / "bad_checks.json").write_text(json.dumps(q))
    assert X.rule_cmd(Namespace(result=str(w / "result.json"), checks=str(w / "bad_checks.json"), again=str(w / "again.json"), out=str(w / "bad.txt"))) is False
    assert "MAIN" not in (w / "bad.txt").read_text()
d = json.loads((w / "result.json").read_text())
d["answers"]["FF - FS; one scan; bias; 253, families alike"][1] += 1e-6
(w / "bad_result.json").write_text(json.dumps(d))
assert Q.compare_cmd(Namespace(fits=str(w / "fits"), parts=str(w / "parts"), result=str(w / "bad_result.json"), out=str(w / "bad_again.json"))) is False
print("TEST DONE")
