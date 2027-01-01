"""Stage 371: the parts of all371.py that decide something, on made-up numbers. First argument: the trial's stage folder (its copy of all371.py, parts, gates and result)."""
import copy
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import all371 as X

work = Path(sys.argv[1])
# 1. the verdicts: all four, both signs, and their borders
for v, line, want in (((.03, .01, .05), .02, "REAL DIFFERENCE, first named better"), ((-.03, -.05, -.01), .02, "REAL DIFFERENCE, first named worse"), ((.02, .001, .05), .02, "REAL DIFFERENCE, first named better"),
                      ((.004, -.01, .019), .02, "NO DIFFERENCE THAT COUNTS"), ((.01, .002, .019), .02, "NO DIFFERENCE THAT COUNTS"), ((.015, .003, .03), .02, "CLEAR BUT SMALL, first named better"),
                      ((-.015, -.03, -.003), .02, "CLEAR BUT SMALL, first named worse"), ((.012, .002, .02), .02, "CLEAR BUT SMALL, first named better"), ((.03, -.001, .06), .02, "CANNOT TELL"), ((.03, 0, .06), .02, "CANNOT TELL"),
                      ((.001, -.02, .01), .02, "CANNOT TELL"), ((.012, .001, .03), .01, "REAL DIFFERENCE, first named better")):
    assert X.word(v, line) == want, (v, line, X.word(v, line))
# 2. question 1 and the twins
assert X.settled((.03, .01, .05), (.033, .01, .05), .02)[0] == "standard folds"
assert X.settled((.03, .01, .05), (.036, .01, .05), .02)[0] == "twin-grouped folds"  # moves by .006
assert X.settled((.0205, .001, .05), (.0195, .001, .05), .02)[0] == "twin-grouped folds"  # another word
# 3. the weights: each family a quarter; the groups
w = X.weights(X.COUNTS)
assert np.isclose(w.sum(), 1) and all(np.isclose(sum(w[i] for i, x in enumerate(X.LIST) if x["family"] == f), .25) for f in X.FAMILIES)
assert tuple(sum(x["family"] == f for x in X.LIST) for f in X.FAMILIES) == X.SIZES and [int((X.weights(g) > 0).sum()) for g in X.GROUPS] == [253, 253, 84, 169, *X.SIZES]
assert sorted(sum((X.chunk_of("bias", i) for i in range(18)), [])) == sorted(X.NAMES) and len(set(X.chunk_of("again", 0))) == 14
old = [x["name"] for x in json.loads((Path(X.B.__file__).parent / "measures.json").read_text())["measures"]]
assert all(X.chunk_of("bias", i) == old[i::6] for i in range(6))
# 4. one-copy intervals: people only. The runs drawn again only where there are three
r = np.random.default_rng(1)
x = r.standard_normal((3, 1001))
assert np.array_equal(X.spread_of(x, True), np.median(x, 0)) and not np.array_equal(X.spread_of(x, False), np.median(x, 0)) and X.spread_of(x, False)[0] == np.median(x[:, 0])
# 5. twins
at, moved = X.together([np.array([0, 3]), np.array([1, 4]), np.array([2, 5])], [(0, 1), (1, 2), (3, 5)])
assert at.tolist() == [0, 0, 0, 0, 1, 0] and moved == 3
scans = r.standard_normal((200, 9, 9, 9)).astype(np.float32)
scans[150] = scans[7] + .4 * r.standard_normal((9, 9, 9))
scans[160] = scans[8] + 1.5 * r.standard_normal((9, 9, 9))  # r about .55: no twin
pairs, largest = X.alike(scans)
assert pairs.tolist() == [[7, 150]] and .8 < largest < 1
# 6. every gate can fail, and then the join writes no result and the rules print no comparison
g = json.loads((work / "gates.json").read_text())
assert all(X.passed(g).values())
changes = {"G1": lambda q: q["G1"].update(files=29), "G2": lambda q: q["G2"].update({"Se T1": 2e-6}), "G2, one missing": lambda q: q["G2"].pop("Ap side"), "G3": lambda q: q["G3"].update({"F16 side": 1e-4}),
           "G4": lambda q: q["G4"].update(side=q["G4"]["nothing adjusted"] - X.CONTROL - .001), "G5": lambda q: q["G5"].update({"cortical thickness": X.TRUE + .001})}
for k, change in changes.items():
    q = copy.deepcopy(g)
    change(q)
    failed = [n for n, ok in X.passed(q).items() if not ok]
    assert len(failed) == 1 and failed[0].startswith(k[:2]), (k, failed)
    (work / "bad_gates.json").write_text(json.dumps(q))
    assert X.rule(work / "result.json", work / "bad_gates.json", work / "bad.txt") is False
    text = (work / "bad.txt").read_text()
    assert "NO COMPARISON IS READ" in text and "QUESTION" not in text and "BIAS LEFT" not in text
# from the part files on: a saved number, a repeated number, a shuffled code and a true measure that are wrong
adni, parts = work.parent, work / "parts"
def broken(name, change):
    f = parts / name
    keep = f.read_bytes()
    with np.load(f) as d:
        v = {k: d[k].copy() for k in d.files}
    change(v)
    np.savez(f, **v)
    out, gates = work / "bad_result.json", work / "bad_gates.json"
    X.join(Namespace(out=str(out), gates=str(gates), parts=str(parts), adni=str(adni), twins=str(work / "twins_test.json")))
    f.write_bytes(keep)
    assert not out.exists(), name
    return [n[:2] for n, ok in X.passed(json.loads(gates.read_text())).items() if not ok]
def add(key, by):
    def change(v):
        v[key][...] += by
    return change
(work / "twins_test.json").write_text(json.dumps({"pairs": 5, "largest": .9, "moved": 3, "people": 982, "folds": []}))
assert broken("bias_Se_T1_0.npz", add("bias", 5e-6)) == ["G2"]  # above G2's 1e-6, below G3's 1e-5
assert broken("again_R1_side_0.npz", add("unread", 1e-4)) == ["G3"]
assert "G4" in broken("bias_X_side_9.npz", add("bias", -3.0))
assert "G5" in broken("true_true_none_17.npz", add("bias", 2.0))
print("GATES CAN FAIL: 6 by their record, 4 from the part files; no result is written")
# 7. a code file that is not the named one
f = adni / X.FILES["T40"][1][0]
keep = f.read_bytes()
f.write_bytes(keep + b"x")
try:
    X.files_cmd(Namespace(adni=str(adni)))
    raise AssertionError("G1 passed a changed file")
except SystemExit as e:
    assert "GATE G1 FAILS" in str(e)
f.write_bytes(keep)
# 8. the recount notices a changed number, and a changed word
again = lambda a, b: subprocess.run([sys.executable, str(Path(X.__file__).with_name("recount371.py")), str(a), str(b), "--parts", str(parts)], capture_output=True, text=True)
d = json.loads((work / "result.json").read_text())
d["answers"]["QUESTION 1; one scan; bias; the 84"][1] += 1e-6
(work / "bad_result.json").write_text(json.dumps(d))
assert "DISAGREES" in again(work / "bad_result.json", work / "rule.txt").stdout
text = (work / "rule.txt").read_text()
cut = text.index("EVERY COMPARISON")
word = next(w for w in ("REAL DIFFERENCE", "CLEAR BUT SMALL", "CANNOT TELL", "NO DIFFERENCE THAT COUNTS") if w in text[cut:])
(work / "bad.txt").write_text(text[:cut] + text[cut:].replace(word, "ANOTHER", 1))
assert "DISAGREES" in again(work / "result.json", work / "bad.txt").stdout
# 9. on these made-up people the answers are what was put in: less noise leaves less bias; identical input gives a plain zero gap
d = json.loads((work / "result.json").read_text())
assert d["answers"]["QUESTION 1; one scan; bias; " + X.COUNTS][0] > 0 and d["answers"]["QUESTION 1; one scan; reading; " + X.COUNTS][0] > 0
print("TRIAL DONE")
