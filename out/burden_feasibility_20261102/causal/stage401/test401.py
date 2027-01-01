"""Run with python -m unittest test401 from the stage directory."""

import unittest

import numpy as np
import torch

from brains401 import SEEDS, planted_scans
from detail401 import DetailLoss, candidates, coarse_basis, local_differences, match, standardize, training_targets
from train401 import ARMS, WIDTH, batches, digest, encoder, global_match, pair, train


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.x = torch.randn(2, 32, 1, 24, 24, 24)

    def test_scenes(self):
        sizes = []
        for seed in SEEDS:
            x, y, diam = planted_scans(torch.zeros_like(self.x), seed)
            torch.testing.assert_close(x[0], -x[1])
            self.assertEqual(y.shape, (32, 6))
            np.testing.assert_array_equal(sorted(diam), [2, 2, 4, 4, 6, 6])
            sizes.append(diam)
        for d in [2, 4, 6]:
            self.assertTrue(((np.array(sizes) == d).sum(0) == 2).all())

    def test_targets(self):
        x = self.x[0]
        basis = coarse_basis(x)
        residual = local_differences(x, basis, 2)
        self.assertLess((basis.T @ residual).abs().max().item(), 1e-4)
        coarse, targets, weight = training_targets(torch.stack([x, -x]))
        self.assertEqual(coarse.shape, (32, 8))
        self.assertEqual(targets.shape, (2, 32, 2, 64))
        torch.testing.assert_close(targets[0], -targets[1])
        torch.testing.assert_close(weight.sum(1), torch.ones(2))
        with self.assertRaises(ValueError):
            training_targets(torch.zeros_like(self.x))

    def test_neighbours_and_positive(self):
        broad = torch.arange(10).float()[:, None]
        people = candidates(broad)
        self.assertEqual(people[0].tolist(), list(range(8)))
        self.assertEqual(people[-1].tolist(), list(range(9, 1, -1)))
        self.assertTrue((people[:, 1:] != people[:, :1]).all())
        self.assertLess(match(broad, broad, people), match(broad, -broad, people))

    def test_cross_view_and_gradients(self):
        nets = pair(encoder())
        targets = training_targets(self.x.requires_grad_())
        loss = DetailLoss(WIDTH, targets)
        places = loss.sample(2, torch.Generator().manual_seed(11))
        self.assertTrue((places[:, :8] < 64).all() and (places[:, 8:] >= 64).all())
        rows = torch.randperm(32)
        z = [net(scan[rows]) for net, scan in zip(nets, self.x.detach().unbind())]
        term = loss(z, rows, places[0])
        ref = 0
        for view in range(2):
            q = loss.heads[view](standardize(z[view]))[:, places[0]]
            tgt = targets[1][1 - view, rows].flatten(1)[:, places[0]]
            error = (q[:, None] - tgt[None, :]).square()
            subset = candidates(targets[0][rows])
            e = error[torch.arange(32)[:, None], subset]
            ref += (e[:, 0] + torch.logsumexp(-e, 1)).mean()
        torch.testing.assert_close(ref, term)
        term.backward()
        self.assertIsNone(self.x.grad)
        for net in nets:
            for layer in (net[0], net[-1]):
                self.assertGreater(layer.weight.grad.norm().item(), 0)

    def test_starts_batches_and_loss(self):
        rows = batches(1, 32, 2)
        nets = pair(encoder())
        initial = digest(nets, rows)
        z = torch.randn(32, WIDTH)
        self.assertLess(global_match([z, z]), global_match([z, z.roll(1, 0)]))
        for arm in ARMS:
            trained, loss = train(arm, nets, self.x, rows, 1)
            self.assertEqual(initial, digest(nets, rows))
            self.assertNotEqual(initial, digest(trained, rows))
            self.assertTrue(np.isfinite(loss).all())
            np.testing.assert_allclose(loss[:, 0], loss[:, 1] + 4 * loss[:, 2], rtol=1e-6)
            self.assertEqual(bool((loss[:, 2] > 0).all()), arm == "detail")
