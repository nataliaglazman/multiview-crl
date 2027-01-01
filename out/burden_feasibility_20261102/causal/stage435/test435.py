"""Check the assignment, loss and gradients against direct calculations on fake rows."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from four435 import loss4, partition


class TestFours(unittest.TestCase):
    def test_assignment(self):
        x = np.random.default_rng(4).normal(size=(32, 10))
        for seed in (42, 1, 2):
            for step in (1, 2, 1001, 20000):
                r, m = (partition(x, arm, seed, step) for arm in ("R", "M"))
                for groups in (r, m):
                    np.testing.assert_array_equal(np.sort(groups.ravel()), np.arange(32))
                np.testing.assert_array_equal(m, partition(x, "M", seed, step))
                np.testing.assert_array_equal(r, partition(x[::-1], "R", seed, step))
                self.assertLess(x[m].var(1).mean(), x[r].var(1).mean())
                z = x[m].reshape(32, 10)
                for i in range(32):
                    for j in range(i):
                        swap = z.copy()
                        swap[[i, j]] = z[[j, i]]
                        self.assertGreaterEqual(swap.reshape(8, 4, 10).var(1).mean() + 1e-10, x[m].var(1).mean())

    def test_loss(self):
        pair = torch.randn(2, 32, 512, dtype=torch.float64, requires_grad=True)
        groups = np.random.default_rng(435).permutation(32).reshape(8, 4)
        loss, acc = loss4(pair, groups)
        slow, hits = [], []
        for g in groups:
            z = [view[g] / (view.std(0) + 1e-6) for view in pair]
            a, b = (q - q.mean(0) for q in z)
            scores = F.cosine_similarity(a[:, None], b[None, :], dim=-1) * 10
            for s in (scores, scores.T):
                slow.append(F.cross_entropy(s, torch.arange(4)))
                hits.append((s.argmax(1) == torch.arange(4)).float().mean())
        ref = sum(slow) / 8
        torch.testing.assert_close(loss, ref)
        torch.testing.assert_close(acc, sum(hits) / 16)
        grad, direct = (torch.autograd.grad(q, pair)[0] for q in (loss, ref))
        torch.testing.assert_close(grad, direct)
        self.assertTrue((grad.norm(dim=-1) > 0).all())
        self.assertEqual(loss4(pair[[0, 0]], groups)[1].item(), 1.)


if __name__ == "__main__":
    unittest.main()
