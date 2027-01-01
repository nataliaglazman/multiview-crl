"""Tests of rules326.py: every branch of the written rules, with the answer worked out by hand. python causal/stage326/test_rules326.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules326 as R  # noqa: E402

K = lambda a, r: {"alike": a, "random": r}
assert R.held([(0.40, 0.41), (0.39, 0.9), (0.9, 0.399), (0.7, 0.8)]) == 2
assert [R.pilot(k) for k in (0, 1, 2)] == ["the strength stays"] * 2 + ["too strong: the pilot is repeated at the next lower strength"]
assert R.pilot(0, 4).startswith("not read")
assert [R.rule1(K(*c)) for c in ((0, 0), (2, 2), (3, 0), (0, 3))] == [R.LOST, R.LOST, R.NOT_LOST, R.NOT_LOST]
assert R.rule1(K(0, 0), 9) == R.UNREAD and R.rule1({"alike": 0}) == R.UNREAD
assert [R.rule2(K(*c)) for c in ((4, 0), (0, 4), (5, 5), (1, 1), (0, 0), (2, 0), (1, 3))] == [R.BACK] * 3 + [R.NOT_BACK] * 2 + [R.MORE_SEEDS] * 2
assert R.rule2({"random": 4}) == R.BACK and R.rule2({"random": 0}) == R.MORE_SEEDS and R.rule2({}) == R.UNREAD
assert [R.rule2({"random": c}, 10) for c in (8, 7, 3, 2)] == [R.BACK, R.SOME, R.SOME, R.NOT_BACK]
assert [R.rule3(K(*c)) for c in ((1, 1), (0, 4), (4, 0), (2, 1), (3, 3))] == [R.REGIONS, R.UNITS, R.UNITS, R.UNSETTLED, R.UNSETTLED]
assert R.better(K(3, 3)) == "alike" and R.better(K(2, 3)) == "random" and R.better({"random": 0}) == "random"
back = R.feature(K(0, 0), K(0, 4), K(0, 0), 0.2, "repaired")
assert back == {"rule 1": R.LOST, "rule 2": R.BACK, "rule 3": R.REGIONS, "rule 4": "repaired", "counts as given back": True}
gone = R.feature(K(0, 1), K(1, 0), K(0, 0), 0.2)
assert gone["rule 2"] == R.NOT_BACK and gone["rule 3"] == R.UNREAD and gone["counts as given back"] is False
units = R.feature(K(0, 0), K(5, 0), K(4, 0), 0.2)
assert units["rule 3"] == R.UNITS and units["counts as given back"] is False
found = R.feature(K(3, 0), K(5, 5), K(0, 0), 0.2)
assert found["rule 1"] == R.NOT_LOST and found["rule 2"] == R.UNREAD and found["counts as given back"] is None
floor = R.feature(K(0, 0), K(5, 5), K(0, 0), 0.41)
assert floor["rule 2"].startswith("not read: an untrained code") and floor["counts as given back"] is None
unsettled = R.feature(K(0, 0), K(5, 0), K(2, 0), 0.1)
assert unsettled["rule 3"] == R.UNSETTLED and unsettled["counts as given back"] is None
assert R.answer(back, back, {"spot": "random", "sulcal": "random"}) == R.ANSWERS[True, True]
assert R.answer(back, back, {"spot": "random", "sulcal": "alike"}).endswith("both kinds of batches.")
assert R.answer(back, gone) == R.ANSWERS[True, False] and R.answer(gone, back) == R.ANSWERS[False, True] and R.answer(gone, units) == R.ANSWERS[False, False]
assert R.answer(back, unsettled).startswith("no row") and "sulcal width" in R.answer(back, unsettled) and "the spot" not in R.answer(back, unsettled)
gate = R.trained({"alike": [("a", 10.0, 6.0), ("b", 10.0, 4.0)], "random": [("c", 10.0, 6.1), ("d", None, 1.0)]}, K(4, 5))
assert gate["alike"]["passes"] and not gate["random"]["passes"] and gate["random"]["slow"] == ["c", "d"]
assert not R.trained({"alike": [("a", 10.0, 1.0)], "random": [("c", 10.0, 1.0)]}, K(3, 4))["alike"]["passes"]
# after the change of 23 Dec, 12:05: two lengths, "still climbing", the longer pilot
L = lambda a, b: {20000: a, 50000: b}
UP, FLAT = {"alike": True, "random": False}, {"alike": False, "random": False}
assert (R.best_length(L(0, 0)), R.best_length(L(3, 3)), R.best_length(L(4, 3)), R.best_length(L(1, 5))) == (50000, 50000, 20000, 50000)
assert R.climbing([0.10, 0.20, 0.30], [0.10, 0.25, 0.90]) and not R.climbing([0.10, 0.20, 0.30], [0.90, 0.24, 0.10])
assert R.climbing([0.0, 0.1, 0.2, 0.3], [0.05, 0.15, 0.25, 0.35]) and not R.climbing([-0.01] * 5, [0.02] * 5) and not R.climbing([0.5] * 5, [0.3] * 5)
assert (R.rule1(K(0, 2), climbs=FLAT), R.rule1(K(0, 2), climbs=UP), R.rule1(K(3, 0), climbs=UP)) == (R.LOST, R.CLIMBING, R.NOT_LOST)
assert (R.rule2(K(0, 1), climbs=UP), R.rule2(K(0, 1), climbs=FLAT), R.rule2(K(0, 4), climbs=UP), R.rule2(K(2, 1), climbs=UP)) == (R.CLIMBING, R.NOT_BACK, R.BACK, R.MORE_SEEDS)
assert (R.rule2({"random": 1}, climbs=UP), R.rule2(K(2, 1), 10, UP), R.rule2(K(2, 1), 10, FLAT)) == (R.MORE_SEEDS, R.CLIMBING, R.NOT_BACK)
assert (R.rule3(K(1, 0), climbs=UP), R.rule3(K(1, 0), climbs=FLAT), R.rule3(K(2, 0), climbs=UP), R.rule3(K(4, 0), climbs=UP)) == (R.CLIMBING, R.REGIONS, R.UNSETTLED, R.UNITS)
up = lambda **x: {arm: x.get(arm, FLAT) for arm in ("whole", "regions", "wide")}
assert R.feature(K(0, 0), K(0, 5), K(0, 0), 0.1, "repaired", up())["counts as given back"] is True
assert R.feature(K(0, 0), K(0, 5), K(0, 0), 0.1, "repaired", up(whole=UP)) == {"rule 1": R.CLIMBING, "rule 2": R.UNREAD, "rule 3": R.UNREAD, "rule 4": R.UNREAD, "counts as given back": None}
assert R.feature(K(0, 0), K(1, 1), K(0, 0), 0.1, None, up(regions=UP))["rule 2"] == R.CLIMBING and R.feature(K(0, 0), K(1, 1), K(0, 0), 0.1, None, up(regions=UP))["counts as given back"] is None
assert R.feature(K(0, 0), K(1, 5), K(0, 0), 0.1, "repaired", up(wide=UP))["rule 3"] == R.CLIMBING and R.feature(K(0, 0), K(1, 5), K(0, 0), 0.1, "repaired", up(wide=UP))["counts as given back"] is None
assert R.feature(K(0, 0), K(1, 5), K(0, 0), 0.1, "repaired") == R.feature(K(0, 0), K(1, 5), K(0, 0), 0.1, "repaired", up())
assert R.pilot_early(1).startswith("go on") and R.pilot_early(2).startswith("too strong") and R.pilot_early(0, 4).startswith("not read")
assert (R.missed(L(1, 0), False), R.missed(L(1, 0), True), R.missed(L(2, 0), False), R.missed(L(0, 2), True)) == ("missed", R.CLIMBING, "learned", "learned")
assert R.pilot_end("missed", "missed") == (True, "the strength stays; the spot is still missed")
assert not R.pilot_end("learned", "missed")[0] and not R.pilot_end("missed", R.CLIMBING)[0] and "wait for the user" in R.pilot_end("missed", "learned")[1]
assert not R.pilot_end("not read: 4 of 5 codes", "missed")[0]
# the first part, 23 Dec, 20:28: g01 and g09 only
near = lambda k, n=5: [0.25] * k + [0.24] * (n - k)
assert R.ruled_out({20000: near(1), 50000: near(1)}, False) and not R.ruled_out({20000: near(1), 50000: near(1)}, True)
assert not R.ruled_out({20000: near(2), 50000: near(0)}, False) and not R.ruled_out({20000: near(0), 50000: near(2)}, False)
for bad in ({50000: near(0)}, {20000: near(0, 4), 50000: near(0)}):
    try:
        R.ruled_out(bad, False)
    except ValueError:
        continue
    raise AssertionError(bad)
assert (R.first_part(K(True, True), 0.1), R.first_part(K(True, False), 0.1), R.first_part(K(False, False), 0.1)) == (R.STOP, R.FOLLOW, R.FOLLOW)
assert R.first_part({"random": True}, 0.1).startswith(R.UNREAD) and R.first_part(K(True, True), 0.40).startswith(R.UNREAD)
print("rules326: all branches as written")
