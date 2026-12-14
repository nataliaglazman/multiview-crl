"""Tests for stage 201's copy of warm.py (--imix, --linear-head) on stand-in tensors (no ADNI data). check_copy.py runs
the trainer itself, original against copy, on a synthetic stand-in bank. Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage201:\
out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage201/test_stage201.py
"""

import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import warm as W  # noqa: E402

assert Path(W.__file__).resolve().parent == HERE, W.__file__


def recipe_args(units):
    args = W.run_args()
    args.content_channels = units
    return args


IDENTITY = types.SimpleNamespace(project=lambda hz: hz)  # the recipe's model.project with no head


class IMixLoss(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(201)
        self.b, self.units = 32, 20
        self.t1 = torch.randn(self.b, self.units, generator=g, dtype=torch.float64)
        self.flair = self.t1 + 0.5 * torch.randn(self.b, self.units, generator=g, dtype=torch.float64)
        self.partner = np.random.default_rng(201).permutation(self.b)
        self.args = recipe_args(self.units)
        self.sim, self.crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()

    def recipe(self, t1, flair):
        return W.T.contrastive_loss(torch.cat([t1, flair]), IDENTITY, self.args, self.sim, self.crit, None)

    def test_recipe_flags(self):
        self.assertTrue(self.args.standardize_code and self.args.cross_view_negs_only)
        self.assertEqual(self.args.tau, 0.1)

    def test_lam_one_is_the_recipe(self):
        mine = W.imix_infonce(self.t1, self.flair, self.partner, 1.0, self.args.tau, self.sim)
        self.assertAlmostEqual(float(mine), float(self.recipe(self.t1, self.flair)), places=10)
        # the mixed view may be FLAIR: rows are then FLAIR codes, and the loss is symmetric
        mine = W.imix_infonce(self.flair, self.t1, self.partner, 1.0, self.args.tau, self.sim)
        self.assertAlmostEqual(float(mine), float(self.recipe(self.t1, self.flair)), places=10)

    def test_lam_zero_is_the_recipe_on_partners(self):
        mine = W.imix_infonce(self.t1, self.flair, self.partner, 0.0, self.args.tau, self.sim)
        self.assertAlmostEqual(float(mine), float(self.recipe(self.t1, self.flair[self.partner])), places=10)

    def test_soft_targets_are_linear_in_lam(self):
        lam = 0.3
        mixed = W.imix_infonce(self.t1, self.flair, self.partner, lam, self.args.tau, self.sim)
        own = self.recipe(self.t1, self.flair)
        swapped = self.recipe(self.t1, self.flair[self.partner])
        self.assertAlmostEqual(float(mixed), float(lam * own + (1 - lam) * swapped), places=10)

    def test_identity_partner_is_the_recipe(self):
        same = np.arange(self.b)
        for lam in (0.0, 0.4, 1.0):
            mine = W.imix_infonce(self.t1, self.flair, same, lam, self.args.tau, self.sim)
            self.assertAlmostEqual(float(mine), float(self.recipe(self.t1, self.flair)), places=10)

    def test_a_code_that_mixes_scores_better(self):
        """Codes that sit between their two subjects' clean codes score better than codes that ignore the partner."""
        lam = 0.6
        between = lam * self.flair + (1 - lam) * self.flair[self.partner]
        good = W.imix_infonce(between, self.flair, self.partner, lam, self.args.tau, self.sim)
        bad = W.imix_infonce(self.flair, self.flair, self.partner, lam, self.args.tau, self.sim)
        self.assertLess(float(good), float(bad))


class LinearHead(unittest.TestCase):
    def setUp(self):
        self.keep = np.zeros(16**3, bool)
        self.keep[: 16**3 // 2] = True

    def test_default_head_is_the_recipes(self):
        pool = W.TailCode(self.keep, latent=24, units=20)
        self.assertIsInstance(pool.head, torch.nn.Sequential)
        self.assertEqual([type(m) for m in pool.head], [torch.nn.Linear, torch.nn.LeakyReLU, torch.nn.Linear])
        self.assertEqual((pool.head[0].out_features, pool.head[2].out_features), (100, 24))

    def test_default_init_draws_as_the_original(self):
        """Building the default TailCode takes the same random draws as before the flag existed."""
        torch.manual_seed(7)
        W.TailCode(self.keep, latent=24, units=20)
        after_copy = torch.rand(3)
        torch.manual_seed(7)
        width = 64 + 64 * 2 * len(W.TailCode.THRESHOLDS)
        torch.nn.Sequential(torch.nn.Linear(width, 100), torch.nn.LeakyReLU(), torch.nn.Linear(100, 24))
        self.assertTrue(torch.equal(after_copy, torch.rand(3)))

    def test_linear_head_round_trip(self):
        torch.manual_seed(0)
        linear = W.TailCode(self.keep, latent=24, units=20, linear_head=True)
        self.assertIsInstance(linear.head, torch.nn.Linear)
        state = linear.state_dict()
        self.assertIn("head.weight", state)
        built_as_recipe = W.TailCode(self.keep, latent=24, units=20)  # as code_audit.load_run builds it
        built_as_recipe.load_state_dict(state)
        self.assertIsInstance(built_as_recipe.head, torch.nn.Linear)
        x = torch.randn(5, linear.head.in_features)
        self.assertTrue(torch.equal(linear.head(x), built_as_recipe.head(x)))

    def test_recipe_state_still_loads(self):
        a = W.TailCode(self.keep, latent=24, units=20)
        b = W.TailCode(self.keep, latent=24, units=20)
        b.load_state_dict(a.state_dict())
        self.assertIsInstance(b.head, torch.nn.Sequential)


if __name__ == "__main__":
    unittest.main()
