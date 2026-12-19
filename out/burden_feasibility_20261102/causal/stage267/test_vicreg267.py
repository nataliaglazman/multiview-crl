"""Tests of stage 267's VICReg loss (vicreg267.py). From causal/stage267: python -m unittest -q test_vicreg267"""

import unittest

import numpy as np
import torch

import vicreg267 as V


def reference(z1, z2, eps=1e-4):
    """The three terms computed directly in NumPy (float64), as the paper's code defines them."""
    n, d = z1.shape
    inv = np.mean((z1 - z2) ** 2)
    var = 0.0
    cov = 0.0
    for z in (z1, z2):
        c = z - z.mean(0)
        var += np.mean(np.maximum(0.0, 1 - np.sqrt(c.var(0, ddof=1) + eps))) / 2
        m = c.T @ c / (n - 1)
        cov += (np.sum(m**2) - np.sum(np.diag(m) ** 2)) / d
    return inv, var, cov


class VicregTest(unittest.TestCase):
    def test_matches_direct_computation(self):
        rng = np.random.default_rng(0)
        for n, d, scale in ((32, 512, 0.3), (8, 5, 2.0), (2, 3, 1.0)):
            z1 = rng.normal(size=(n, d)) * scale
            z2 = z1 + rng.normal(size=(n, d)) * 0.5
            loss, terms = V.vicreg(torch.from_numpy(z1), torch.from_numpy(z2))
            inv, var, cov = reference(z1, z2)
            self.assertAlmostEqual(float(terms["inv"]), inv, places=10)
            self.assertAlmostEqual(float(terms["var"]), var, places=10)
            self.assertAlmostEqual(float(terms["cov"]), cov, places=8)
            self.assertAlmostEqual(float(loss), 25 * inv + 25 * var + cov, places=7)

    def test_coefficients_are_the_papers(self):
        self.assertEqual((V.SIM, V.STD, V.COV, V.EPS), (25.0, 25.0, 1.0, 1e-4))
        z1, z2 = torch.randn(16, 7, dtype=torch.float64), torch.randn(16, 7, dtype=torch.float64)
        loss, t = V.vicreg(z1, z2, sim=2.0, std=3.0, cov=5.0)
        self.assertAlmostEqual(float(loss), float(2 * t["inv"] + 3 * t["var"] + 5 * t["cov"]), places=10)

    def test_collapsed_code_pays_the_variance_term(self):
        z = torch.ones(32, 512, dtype=torch.float64) * 3.0
        loss, t = V.vicreg(z, z.clone())
        self.assertEqual(float(t["inv"]), 0.0)
        self.assertEqual(float(t["cov"]), 0.0)
        self.assertAlmostEqual(float(t["var"]), 1 - np.sqrt(1e-4), places=12)
        self.assertAlmostEqual(float(loss), 25 * (1 - np.sqrt(1e-4)), places=10)

    def test_spread_code_pays_no_variance_term(self):
        z = torch.randn(256, 4, dtype=torch.float64) * 5.0
        _, t = V.vicreg(z, z.clone())
        self.assertEqual(float(t["var"]), 0.0)
        self.assertEqual(float(t["inv"]), 0.0)

    def test_covariance_floor_at_batch_32(self):
        """In a batch of 32 a 512-unit code's covariance has rank <= 31: with every variance 1 the term is >= 31.03."""
        self.assertAlmostEqual(V.covariance_floor(32, 512), 2 * (512 / 31 - 1), places=12)
        self.assertEqual(V.covariance_floor(32, 16), 0.0)
        rng = np.random.default_rng(1)
        for _ in range(5):
            z = rng.normal(size=(32, 512))
            z = (z - z.mean(0)) / z.std(0, ddof=1)  # every unit's batch variance exactly 1
            _, t = V.vicreg(torch.from_numpy(z), torch.from_numpy(z.copy()))
            self.assertGreaterEqual(float(t["cov"]), V.covariance_floor(32, 512) - 1e-9)
        rank_one = np.outer(rng.normal(size=32), np.ones(512))  # all units one direction: far above the floor
        rank_one = (rank_one - rank_one.mean(0)) / rank_one.std(0, ddof=1)
        _, t = V.vicreg(torch.from_numpy(rank_one), torch.from_numpy(rank_one.copy()))
        self.assertAlmostEqual(float(t["cov"]), 2 * (512 * 512 - 512) / 512, places=6)

    def test_gradient_reaches_both_views(self):
        z1 = torch.randn(32, 64, requires_grad=True)
        z2 = torch.randn(32, 64, requires_grad=True)
        loss, terms = V.vicreg(z1, z2)
        loss.backward()
        for z in (z1, z2):
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertGreater(float(z.grad.abs().sum()), 0.0)
        self.assertFalse(any(t.requires_grad for t in terms.values()))

    def test_off_diagonal(self):
        m = torch.arange(16.0).view(4, 4)
        expected = m[~torch.eye(4, dtype=torch.bool)]
        self.assertTrue(torch.equal(V.off_diagonal(m), expected))
        with self.assertRaises(ValueError):
            V.off_diagonal(torch.zeros(3, 4))

    def test_refuses_bad_shapes(self):
        for a, b in ((torch.zeros(4, 3), torch.zeros(4, 2)), (torch.zeros(1, 3), torch.zeros(1, 3)),
                     (torch.zeros(4), torch.zeros(4))):
            with self.assertRaises(ValueError):
                V.vicreg(a, b)

    def test_draws_no_random_numbers(self):
        state = torch.get_rng_state()
        V.vicreg(torch.ones(8, 3) + torch.arange(8.0)[:, None], torch.ones(8, 3))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
