"""Mathematical identities and checks on simulated data, independent of trained models."""
import unittest

import numpy as np
import torch

from measure import spectrum
from score import log_volume, relative_log, paired_directions, score_one
from controls import control
from roster import runs


class Tests(unittest.TestCase):
    def test_equal_axis(self):
        np.testing.assert_allclose(relative_log(np.full((2, 7), 5.)), 0.)
        self.assertTrue(np.isneginf(relative_log(np.arange(7.))))
        self.assertTrue(np.isneginf(relative_log(np.zeros(7))))
        self.assertAlmostEqual(np.exp2(log_volume(np.array([4., 9., 25.]))), 30.)

    def test_units(self):
        e = np.random.default_rng(2).lognormal(size=(32, 7))
        np.testing.assert_allclose(relative_log(e), relative_log(e*3.217e-5), atol=1e-12)
        self.assertLessEqual(relative_log(e).max(), 0.)

    def test_spectrum(self):
        torch.manual_seed(373)
        z = torch.randn(16, 8, dtype=torch.double)
        a = torch.randn(16, 8, 32, dtype=torch.double)
        values, _ = spectrum(a @ a.mT, z)
        for i, y in enumerate(z):
            def f(dx):
                return torch.nn.functional.normalize(y + a[i]@dx, dim=0)
            j = torch.autograd.functional.jacobian(f, torch.zeros(32, dtype=torch.double))
            torch.testing.assert_close(values[i], torch.linalg.svdvals(j)[:7].flip(0)**2)

    def test_shared(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(2, 2000, 8))
        x[1, :, :6] = x[0, :, :6]
        self.assertEqual(paired_directions(x[:, :1000], x[:, 1000:]), 6)
        self.assertEqual(paired_directions(x[:,:1000] * 0, x[:,1000:] * 0), 0)

    def test_analytic_model(self):
        rng = np.random.default_rng(101)
        x = rng.normal(size=(128, 8))
        a = control(x, np.eye(8), "intact")
        b = control(x, np.linalg.qr(rng.normal(size=(8,8)))[0], "intact")
        np.testing.assert_allclose(a, b, atol=1e-11)
        fit, test = np.stack([x, x]), np.stack([x, x])
        e = np.ones((2, len(x), 3, 7))
        self.assertEqual(score_one(e, fit, test)["warning"], 0)
        e[:, :, 0, 0] = 0
        self.assertEqual(score_one(e, fit, test)["warning"], 1)

    def test_roster(self):
        self.assertEqual(len({path for *_, path in runs()}), 80)


if __name__ == "__main__":
    unittest.main()
