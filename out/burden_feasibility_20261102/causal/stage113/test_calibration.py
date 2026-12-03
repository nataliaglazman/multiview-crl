"""Tests for stage 113's calibration.py (rule V and the calibrated width; no ADNI data).

    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage113/test_calibration.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration as C  # noqa: E402


class RuleV(unittest.TestCase):
    def test_levels_off(self):
        self.assertEqual(C.rule_v({64: 14.2, 96: 14.9, 128: 15.6}, True), "levels off")

    def test_keeps_growing(self):
        self.assertEqual(C.rule_v({64: 14.2, 96: 15.0, 128: 17.3}, True), "keeps growing")
        self.assertEqual(C.rule_v({64: 14.2, 96: 14.0, 128: 17.3}, True), "unresolved")  # 96 not above 64

    def test_unresolved_and_edges(self):
        self.assertEqual(C.rule_v({64: 14.2, 96: 15.0, 128: 16.0}, True), "unresolved")
        self.assertEqual(C.rule_v({64: 14.2, 96: 15.0, 128: float("inf")}, True), "keeps growing")
        self.assertEqual(C.rule_v({64: 14.2, 96: None, 128: 15.0}, True), "incomplete")
        self.assertTrue(C.rule_v({64: 14.2, 96: 14.5, 128: 14.6}, False).startswith("described only"))


class Calibrated(unittest.TestCase):
    def test_median_over_conditions(self):
        flat = [float(d) for d in C.DIMS]
        cv = {("a",): {128: flat}, ("b",): {128: [d - 1 for d in flat]}, ("c",): {128: [d + 1 for d in flat]}}
        t, per = C.calibrated(cv, 128, 15.0)
        self.assertAlmostEqual(t, 15.0)
        self.assertEqual(sorted(per), [14.0, 15.0, 16.0])
        t, _ = C.calibrated(cv, 128, 99.0)
        self.assertEqual(t, float("inf"))
        t, _ = C.calibrated(cv, 128, 1.0)
        self.assertIsNone(t)

    def test_bank_like_is_stage_108s(self):
        conds = C.bank_like()
        self.assertEqual(len(conds), 7)
        self.assertIn(("uniform", 0.75, 0.005), conds)
        self.assertIn(("gaussian", 1.5, 0.0), conds)


if __name__ == "__main__":
    unittest.main()
