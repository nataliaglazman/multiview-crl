"""Tests for stage 127's calibration_512.py (rule Y, seeds, and stages 113's and 114's widths kept; no ADNI data).

    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage127/test_calibration_512.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration_512 as C  # noqa: E402


class RuleY(unittest.TestCase):
    def test_levels_off(self):
        self.assertEqual(C.rule_y(15.65, 16.9, True, 3), "levels off")
        self.assertEqual(C.rule_y(15.65, 14.2, True, 2), "levels off")

    def test_keeps_growing(self):
        self.assertEqual(C.rule_y(15.5, 18.5, True, 3), "keeps growing")  # exactly 3 above (exact in binary)
        self.assertEqual(C.rule_y(15.65, 18.7, True, 3), "keeps growing")
        self.assertEqual(C.rule_y(15.65, float("inf"), True, 3), "keeps growing")

    def test_unresolved(self):
        self.assertEqual(C.rule_y(15.65, 17.3, True, 3), "unresolved")
        self.assertEqual(C.rule_y(15.65, 14.0, True, 3), "unresolved")

    def test_incomplete_and_unreadable(self):
        self.assertEqual(C.rule_y(15.65, 16.0, True, 1), "incomplete")
        self.assertEqual(C.rule_y(15.65, None, True, 3), "incomplete")
        self.assertTrue(C.rule_y(15.65, 16.0, False, 3).startswith("described only"))


class Seeds(unittest.TestCase):
    def test_by_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"
            p.write_text(json.dumps({"c256_s42": {"units": 256, "twonn": 17.0}, "c256_s1": {"units": 256, "twonn": 18.0},
                                     "c128_s2": {"units": 128, "twonn": 16.5}}))
            self.assertEqual(C.by_seed([p]), {256: {"42": 17.0, "1": 18.0}, 128: {"2": 16.5}})


class StageCalibration(unittest.TestCase):
    path = Path(__file__).resolve().parent / "calibration.json"

    @unittest.skipUnless(path.exists(), "part C has not run")
    def test_stage_114_widths_unchanged(self):
        report = json.loads(self.path.read_text())
        old = json.loads(C.STAGE114.read_text())
        for k, v in old["main"].items():
            self.assertEqual(report["main"][k], v)
        cv = C.curves(report)
        self.assertAlmostEqual(C.V.calibrated(cv, 64, 14.65)[0], 14.24, delta=0.01)
        self.assertAlmostEqual(C.V.calibrated(cv, 128, 16.6346)[0], 15.65, delta=0.01)
        self.assertAlmostEqual(C.V.calibrated(cv, 256, 18.07)[0], 16.78, delta=0.01)


if __name__ == "__main__":
    unittest.main()
