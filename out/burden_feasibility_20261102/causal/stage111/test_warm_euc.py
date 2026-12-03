"""Tests for stage 111's --euclidean option in warm_euc.py (rules in HANDOFF section 6). No bank or GPU needed.

PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage111 -p 'test_*.py'
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warm_euc as W  # noqa: E402

COSINE = torch.nn.CosineSimilarity(dim=-1)
FEASIBILITY = Path(__file__).resolve().parents[2]


def code(b=16, units=8, seed=0):
    return torch.randn(2 * b, units, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def manual(c, units, tau):
    b = c.shape[0] // 2
    views = [c[:b, :units], c[b:, :units]]
    views = [(v - v.mean(0)) / (v.std(0) + 1e-6) for v in views]
    target = torch.arange(b)
    total = 0.0
    for i, j in ((0, 1), (1, 0)):
        logits = -((views[i][:, None, :] - views[j][None, :, :]) ** 2).mean(-1) / tau
        total = total + F.cross_entropy(logits, target)
    return total


class EuclideanInfoNCE(unittest.TestCase):
    def test_matches_a_direct_computation(self):
        c = code()
        self.assertAlmostEqual(float(W.euclidean_infonce(c, 8, 0.2)), float(manual(c, 8, 0.2)), places=10)

    def test_uses_only_the_first_units(self):
        c = code(units=10)
        changed = c.clone()
        changed[:, 8:] = torch.randn_like(changed[:, 8:])
        self.assertAlmostEqual(float(W.euclidean_infonce(c, 8, 0.2)), float(W.euclidean_infonce(changed, 8, 0.2)))

    def test_rows_of_equal_length_give_the_recipes_loss(self):
        """With every standardized row rescaled to length sqrt(units), tau .2 here is the recipe's cosine at .1."""

        def equal_length(hz):
            hz = (hz - hz.mean(1, keepdim=True)) / (hz.std(1, keepdim=True) + 1e-6)
            return F.normalize(hz, dim=-1) * hz.shape[-1] ** 0.5

        c = code()
        with mock.patch.object(W.T, "standardize_contrastive_code", equal_length):
            euclidean = W.euclidean_infonce(c, 8, 0.2)
            recipe = W.hard_negative_infonce(c, 8, 0.1, 0.0, COSINE)
        self.assertAlmostEqual(float(euclidean), float(recipe), places=8)

    def test_a_rows_length_now_counts(self):
        """Scaling one subject's row changes the loss here but not the recipe's cosine."""
        c = code()
        hz = W.T.standardize_contrastive_code(torch.stack([c[:16], c[16:]]))
        scaled = hz.clone()
        scaled[0, 3] *= 3.0
        with mock.patch.object(W.T, "standardize_contrastive_code", lambda x: x):
            before = (W.euclidean_infonce(torch.cat(list(hz)), 8, 0.2), W.hard_negative_infonce(
                torch.cat(list(hz)), 8, 0.1, 0.0, COSINE))
            after = (W.euclidean_infonce(torch.cat(list(scaled)), 8, 0.2), W.hard_negative_infonce(
                torch.cat(list(scaled)), 8, 0.1, 0.0, COSINE))
        self.assertNotAlmostEqual(float(before[0]), float(after[0]), places=3)
        self.assertAlmostEqual(float(before[1]), float(after[1]), places=10)

    def test_unchanged_by_each_views_shift_and_scale(self):
        c = code()
        moved = c.clone()
        moved[:16] = moved[:16] * torch.linspace(0.5, 3.0, 8, dtype=c.dtype) + 2.0
        moved[16:] = moved[16:] * 0.25 - 1.0
        # equal up to the 1e-6 the standardization adds to each SD
        self.assertAlmostEqual(float(W.euclidean_infonce(c, 8, 0.2)), float(W.euclidean_infonce(moved, 8, 0.2)),
                               delta=1e-3)

    def test_one_unit_still_has_a_gradient(self):
        c = code(units=1).requires_grad_(True)
        W.euclidean_infonce(c, 1, 0.2).backward()
        self.assertGreater(float(c.grad.abs().sum()), 0.0)


class Refusals(unittest.TestCase):
    BASE = ["warm_euc.py", "no_bank", "no_out", "cold", "10", "10", "--pool", "tail", "--patch-weight", "0",
            "--contrastive-loss-type", "infonce"]

    def refused(self, *extra):
        # warm.py reads reference/flags.txt from its own folder; on the cluster the copy sits beside warm.py
        with mock.patch.object(W, "HERE", FEASIBILITY), mock.patch.object(sys, "argv", self.BASE + list(extra)):
            with self.assertRaises(ValueError) as caught:
                W.main()
        return str(caught.exception)

    def test_refuses_tau_queue_and_critic_weights(self):
        for extra in (("--tau", "0.5"), ("--queue", "64"), ("--critic-weights", "main")):
            self.assertIn("--euclidean", self.refused("--euclidean", "0.2", *extra))

    def test_refuses_a_non_positive_temperature(self):
        for bad in ("0", "-0.2", "nan"):
            self.assertIn("--euclidean", self.refused("--euclidean", bad))


if __name__ == "__main__":
    unittest.main()
