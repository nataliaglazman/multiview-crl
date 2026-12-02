"""backbone_chart.py (stage 92 B): the features it charts, "complete" and rule B.

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python -m unittest tests.test_backbone_chart
"""

import unittest

import backbone_chart as BC
import numpy as np


class Pieces(unittest.TestCase):
    def test_features_are_gap_then_moments_per_view(self):
        gap, moments = np.zeros((2, 5, 64)), np.ones((2, 5, 192))
        f = BC.features(gap, moments)
        self.assertEqual(f.shape, (2, 5, 256))
        self.assertEqual(float(f[:, :, :64].sum()), 0.0)
        self.assertEqual(float(f[:, :, 64:].min()), 1.0)

    def test_complete_needs_the_hold_and_the_section(self):
        self.assertTrue(BC.complete(True, 0.95))
        self.assertTrue(BC.complete(True, 0.948))
        self.assertFalse(BC.complete(True, 0.947))
        self.assertFalse(BC.complete(False, 0.99))

    def test_rule_b(self):
        self.assertEqual(BC.rule_b([True] * 8 + [False] * 2), (8, "works"))
        self.assertEqual(BC.rule_b([True] * 6 + [False] * 4), (6, "unresolved"))
        self.assertEqual(BC.rule_b([True] * 5 + [False] * 5), (5, "fails"))


if __name__ == "__main__":
    unittest.main()
