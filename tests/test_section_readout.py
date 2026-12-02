"""section_readout.py (stage 91): cell coordinates, tail moments, the steps, T, the decision, and the two classifiers.

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python -m unittest tests.test_section_readout
"""

import unittest

import numpy as np
import section_readout as SR
import torch


class Moments(unittest.TestCase):
    def test_cell_coordinates(self):
        c = SR.cell_coordinates(np.ones(8, dtype=bool))  # 2 x 2 x 2: every corner
        np.testing.assert_array_equal(np.abs(c), np.ones((8, 3)))
        np.testing.assert_array_equal(c[0], [-1, -1, -1])
        np.testing.assert_array_equal(c[-1], [1, 1, 1])
        keep = np.zeros(16**3, dtype=bool)
        keep[np.ravel_multi_index((15, 0, 8), (16, 16, 16))] = True
        np.testing.assert_allclose(SR.cell_coordinates(keep)[0], [1, -1, 8 / 7.5 - 1])
        with self.assertRaises(ValueError):
            SR.cell_coordinates(np.ones(10, dtype=bool))

    def test_tail_moments_locate_abnormal_mass(self):
        keep = np.ones(27, dtype=bool)  # 3 x 3 x 3
        coords = torch.tensor(SR.cell_coordinates(keep), dtype=torch.float32)
        z = torch.zeros(1, 2, 27)
        at = np.ravel_multi_index((2, 1, 0), (3, 3, 3))  # x = 1, y = 0, z = -1
        z[0, 0, at] = 5.0  # channel 0: one abnormal cell, 3 above the threshold
        z[0, 1, :] = 1.5  # channel 1: everywhere within the normal range
        m = SR.tail_moments(z, coords).reshape(1, 2, 2, 3)  # (batch, sign, channel, axis)
        np.testing.assert_allclose(m[0, 0, 0].numpy(), np.array([1, 0, -1]) * 3 / 27, atol=1e-7)
        self.assertEqual(float(m[0, :, 1].abs().sum()), 0.0)  # normal cells contribute nothing
        self.assertEqual(float(m[0, 1].abs().sum()), 0.0)  # no negative tail
        z[0, 0, at] = -5.0
        m = SR.tail_moments(z, coords).reshape(1, 2, 2, 3)
        np.testing.assert_allclose(m[0, 1, 0].numpy(), np.array([1, 0, -1]) * 3 / 27, atol=1e-7)


class Rules(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(SR.step(0.06), "yes")
        self.assertEqual(SR.step(0.05), "yes")
        self.assertEqual(SR.step(0.03), "unresolved")
        self.assertEqual(SR.step(0.019), "no")
        self.assertEqual(SR.step(-0.10), "no")

    def test_threshold(self):
        self.assertAlmostEqual(SR.threshold([0.99, 1.0, 0.98]), 0.95)
        self.assertAlmostEqual(SR.threshold([0.90, 0.92, 0.91]), 0.88)

    def test_decision(self):
        self.assertIn("tail moments get a training test", SR.decision("no", "no", "yes", 0.9))
        self.assertIn("the lever is the loss", SR.decision("no", "yes", "no", 0.9))
        self.assertIn("only the evaluation's probe", SR.decision("yes", "no", "no", 0.96))
        self.assertIn("the user decides", SR.decision("no", "no", "no", 0.90))
        self.assertIn("the user decides", SR.decision("no", "unresolved", "no", 0.97))


class Readers(unittest.TestCase):
    def test_svm_reads_what_a_linear_probe_cannot(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 2))
        y = (np.linalg.norm(x, axis=1) > 1.2).astype(int) + 2 * (x[:, 0] > 0)  # rings by side: four classes
        self.assertGreater(SR.svm(x, y), SR.logistic(x, y) + 0.15)
        self.assertGreater(SR.svm(x, y), 0.9)

    def test_ridge_r2(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(300, 4))
        self.assertGreater(SR.ridge_r2(x, x @ np.array([1.0, -2.0, 0.5, 0.0]) + 0.1 * rng.normal(size=300)), 0.99)
        self.assertLess(SR.ridge_r2(x, rng.normal(size=300)), 0.05)


if __name__ == "__main__":
    unittest.main()
