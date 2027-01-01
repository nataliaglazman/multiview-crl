"""Check the readout, size assignment, decision and negative controls on made-up data."""

import unittest

import numpy as np

from score401 import METHODS, SEEDS, SPLITS, TEST, compare, grouped, predict, r2, report


class ReaderChecks(unittest.TestCase):
    def test_read_without_test_labels(self):
        x = np.random.default_rng(5).normal(size=(sum(SPLITS.values()), 3))
        y = np.column_stack([x[:, 0], x[:, 1] * x[:, 2]])
        model = predict(x, y)
        self.assertTrue((r2(y[TEST], model) > 0.99).all())
        self.assertLess(r2(y[TEST], predict(x, y, linear=True))[1], 0.05)
        y[TEST] = np.nan
        np.testing.assert_array_equal(predict(x, y), model)

    def test_rotations(self):
        np.testing.assert_allclose(grouped(np.arange(8), np.array([4, 4, 6, 6, 2, 2])), [4.5, 0.5, 2.5, 6, 7])

    def test_weaker_then_difference(self):
        a = np.ones((6, 2, 5))
        b = np.full_like(a, 0.1)
        b[:, 0] = 0.7
        a[:, 0] = 0.6
        delta, met = compare(a, b)
        self.assertFalse(met)  # first scan loses, even though the minimum improves
        np.testing.assert_allclose(delta, 0.5)
        a[:, 0] = 0.9
        a[:1] = 0
        self.assertTrue(compare(a, b)[1])
        a[:2] = 0
        self.assertFalse(compare(a, b)[1])

    def test_credit_requires_both_and_checks(self):
        a = {name: np.zeros((6, 2, 5)) for name in METHODS}
        b = {name: np.zeros_like(v) for name, v in a.items()}
        a["raw"] = np.ones((6, 2, 3))
        training = [(s, arm, 1, 1, 0, 0.5, 0.5, 0) for s in SEEDS for arm in ("ae", "plain", "detail")]
        a["detail"][:, :, 0] = 0.1
        self.assertIn("Credit added task = True", report(a, b, training))
        a["plain"][:, :, 0] = 0.1
        text = report(a, b, training)
        self.assertIn("Advantage over autoencoder = True", text)
        self.assertIn("Credit added task = False", text)
        a["plain"][:, :, 0] = 0
        a["plain"][:, :, 1] = 0.04
        self.assertIn("Credit added task = False", report(a, b, training))
        b["plain"][:, :, 0] = 0.1
        self.assertIn("No verdict", report(a, b, training))
