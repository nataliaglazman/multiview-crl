"""Synthetic checks. Run with the stage directory and stage401 on PYTHONPATH."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

import detail401
import detail402 as d


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(112)
        self.vol = torch.randn(2, 32, 1, 24, 24, 24)
        self.views = list(self.vol[:, :, 0])

    def test_equivalent(self):
        ref = detail401.training_targets(self.vol)
        actual = d.fit(self.views, "cpu")
        for x, y in zip(ref, actual):
            torch.testing.assert_close(x, y, atol=3e-5, rtol=1e-5)

    def test_zero_background(self):
        a = self.views
        a[1][:, :12] = 0
        basis = d.basis(a[1], "cpu")
        for scale in (1, 2):
            _, mask = d.differences(a[1], basis, 0, scale)
            self.assertFalse(mask.any())
        _, t, p = d.fit(a, "cpu")
        self.assertLessEqual(t.size(-1), 32)
        torch.testing.assert_close(p.sum(1), torch.ones(2))
        self.assertTrue(torch.isfinite(t).all())

    def test_resume_and_update(self):
        class Bank:
            t1, flair = [a.numpy() for a in self.views]

            def __len__(self):
                return len(self.t1)

        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(out=Path(folder), steps=100, device="cpu", seed=42)
            state = torch.get_rng_state()
            loss, sites = d.prepare(Bank(), 12, args)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            z = torch.randn(2, 32, 12, requires_grad=True)
            rows = torch.randperm(32)
            loss(z, rows, sites[0]).backward()
            self.assertTrue((z.grad.norm(dim=(1, 2)) > 0).all())
            with torch.no_grad():
                loss.heads[0].bias.add_(1)
            reloaded, same = d.prepare(Bank(), 12, args)
            reloaded.load_state_dict(loss.state_dict())
            torch.testing.assert_close(same, sites)
            torch.testing.assert_close(reloaded(z, rows, same[72]), loss(z, rows, sites[72]))
