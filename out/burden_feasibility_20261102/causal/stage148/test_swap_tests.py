"""Tests for stage 148's swap_tests.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage148/test_swap_tests.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned copies come first
import swap_tests as S  # noqa: E402


def stand_in(n=360, seed=0, leak=True):
    """Other codes; a target that is a non-linear function of them; L that repeats it (leak) or carries a signal of
    its own."""
    rng = np.random.default_rng(seed)
    other = rng.normal(size=(n, 6))
    hidden = other[:, 0] ** 2 - 1  # not linear in the other codes' components, but easy for the kernel
    own = rng.normal(size=n)
    driver = hidden if leak else own
    # a leak repeats what the other codes hold, no more precisely than they hold it
    l = np.column_stack([driver + (1.0 if leak else 0.3) * rng.normal(size=n), rng.normal(size=(n, 4))])
    ids = np.array([f"S{i:04d}" for i in range(n)])
    values = {s: {t: float(driver[i] + 0.5 * rng.normal()) for t in S.L.TARGETS[:3]} for i, s in enumerate(ids)}
    return ids, other, l, values


class StrongBase(unittest.TestCase):
    def setUp(self):
        S._CACHE.clear()

    def test_the_strong_base_shrinks_a_leak_and_keeps_own_signal(self):
        """A strong base cuts a leak's partial R2 by more than half (it cannot erase it: the other codes' signal is
        estimated, not known) and leaves a signal of L's own about as it was."""
        mean = lambda c: np.mean([r["partial_r2"] for r in c["targets"].values() if r])  # noqa: E731
        with mock.patch.object(S, "PERMS_DESCRIBED", 300), mock.patch.object(S, "PERMS_RULED", 300):
            ids, other, l, values = stand_in(leak=True)
            out = S.arm_tests("C1", l, other, values, {}, {}, ids, kinds=("B10", "strong"))
            self.assertEqual(len(S.associated(out["B10"])), 3)  # the linear base misses the non-linear part
            self.assertLess(mean(out["strong"]), 0.5 * mean(out["B10"]))
            S._CACHE.clear()
            ids, other, l, values = stand_in(leak=False, seed=1)
            out = S.arm_tests("C1", l, other, values, {}, {}, ids, kinds=("B10", "strong"))
            self.assertEqual(len(S.associated(out["strong"])), 3)
            self.assertGreater(mean(out["strong"]), 0.8 * mean(out["B10"]))

    def test_the_cache_is_shared_by_arms_with_the_same_e(self):
        ids, other, l, values = stand_in(n=200, seed=2)
        with mock.patch.object(S, "PERMS_DESCRIBED", 50), mock.patch.object(S, "PERMS_RULED", 50):
            S.arm_tests("C1", l, other, values, {}, {}, ids, kinds=("strong",))
            n = len(S._CACHE)
            S.arm_tests("Cx", l, other, values, {}, {}, ids, kinds=("strong",))  # Cx has C1's E
            self.assertEqual(len(S._CACHE), n)

    def test_leak(self):
        rng = np.random.default_rng(3)
        other = rng.normal(size=(300, 5))
        self.assertGreater(S.leak(np.column_stack([np.sin(other[:, 0]), other[:, 1] ** 2]), other), 0.5)
        self.assertLess(S.leak(rng.normal(size=(300, 2)), other), 0.05)


def cell(assoc, r2=0.03, n=29):
    names = list(S.L.TARGETS)[:26]
    t = {x: {"partial_r2": r2 if x in assoc else 0.001, "p": 0.01, "q": 0.01 if x in assoc else 0.5} for x in names}
    return {"targets": t, "prognosis": {}}


class Rules(unittest.TestCase):
    def test_s_and_w(self):
        names = list(S.L.TARGETS)
        old = cell(names[:19])
        rep = {"arms": {"C147": {"tests": {"strong+acq": cell(names[:12], r2=0.02)}},
                        "C1": {"tests": {"strong+acq": cell(names[:10], r2=0.03)}},
                        "A1": {"tests": {"strong+acq": cell(names[:2], r2=0.01)}}}}
        self.assertEqual(S.verdict_s(rep, old)[0], "survives")
        rep["arms"]["C147"]["tests"]["strong+acq"] = cell(names[:2])
        self.assertEqual(S.verdict_s(rep, old)[0], "vanishes")
        self.assertEqual(S.verdict_w(rep)[0], "specific")
        rep["arms"]["A1"]["tests"]["strong+acq"] = cell(names[:9], r2=0.03)
        self.assertEqual(S.verdict_w(rep)[0], "not specific")
        rep["arms"]["A1"]["tests"]["strong+acq"] = cell(names[:9], r2=0.01)  # as many, but smaller
        self.assertEqual(S.verdict_w(rep)[0], "partly")
        rep["arms"]["C1"]["tests"]["strong+acq"] = cell([])
        rep["arms"]["A1"]["tests"]["strong+acq"] = cell([])
        self.assertEqual(S.verdict_w(rep)[0], "neither")

    def test_replicas_and_the_rules_end_to_end(self):
        names = list(S.L.TARGETS)
        s147 = {"targets": cell(names[:19])["targets"], "prognosis": {"conversion_cox": {"lr": 13.6, "p": 0.02, "q": 0.04},
                                                                       "cdrsb_decline": {"partial_r2": 0.03, "p": 0.04, "q": 0.06}}}
        b10 = {"targets": s147["targets"], "prognosis": {"conversion_cox": {"lr": 13.62, "p": 0.03, "q": 0.05},
                                                         "cdrsb_decline": {"partial_r2": 0.0301, "p": 0.05, "q": 0.07}}}
        arm = lambda c: {"shares": {"T1": 0.062, "FLAIR": 0.057}, "l_share": 0.5, "leak": 0.02,  # noqa: E731
                         "tests": {k: c for k in S.BASES} | {"B10": b10}}
        rep = {"arms": {"C147": arm(cell(names[:12])), "C1": arm(cell(names[:10])), "A1": arm(cell(names[:2])),
                        "Cx": arm(cell(names[:5]))}, "subjects": {"all": 10}}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "s.json").write_text(json.dumps(rep))
            (d / "143.json").write_text(json.dumps({"ae64+ae16": {"T1": {"share": 0.062}, "FLAIR": {"share": 0.0572}}}))
            (d / "147.json").write_text(json.dumps(s147))
            for i in (1, 2):
                (d / f"t{i}.json").write_text(json.dumps({"views": {"t1": {"stopped": "patience"},
                                                                    "flair": {"stopped": "patience"}}}))
            v = S.rules(d / "s.json", d / "143.json", d / "147.json", d / "t1.json", d / "t2.json", d / "rules.txt")
            self.assertEqual((v["replicas"], v["C"], v["S"], v["W"]), (True, True, "survives", "specific"))
            self.assertTrue((d / "rules.txt").read_text().startswith("== Stage 148"))
            (d / "t2.json").write_text(json.dumps({"views": {"t1": {"stopped": "cap"}, "flair": {"stopped": "patience"}}}))
            v = S.rules(d / "s.json", d / "143.json", d / "147.json", d / "t1.json", d / "t2.json")
            self.assertEqual((v["S"], v["W"]), ("survives", "not read"))
            s147["prognosis"]["conversion_cox"]["lr"] = 14.0  # a replica cell off: nothing is read
            (d / "147.json").write_text(json.dumps(s147))
            self.assertEqual(S.rules(d / "s.json", d / "143.json", d / "147.json", d / "t1.json", d / "t2.json")["S"],
                             "not read")


if __name__ == "__main__":
    unittest.main()
