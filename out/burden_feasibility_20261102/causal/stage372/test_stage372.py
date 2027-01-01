"""Numerical and statistical checks for stage 372. No data files required."""
import itertools
import json
import math
import unittest

import numpy as np
import torch

import judge
import volume


def manual(scores, labels, groups):
    return sum((1 if scores[i] < scores[j] else .5 if scores[i] == scores[j] else 0)
               for i, a in enumerate(labels) for j, b in enumerate(labels)
               if a and not b and groups[i] == groups[j])


class Check(unittest.TestCase):
    def test_rank(self):
        x = np.array([4., 4., 5., 0., 2., 1., 3.])
        y = np.array([1, 0, 0, 1, 0, 1, 0], bool)
        for blocks in (np.zeros(len(x)), np.array([0, 0, 0, 1, 1, 1, 1])):
            values = [manual(x, a, blocks) for a in itertools.product((0, 1), repeat=len(y))
                      if all(sum(np.array(a)[blocks == b]) == sum(y[blocks == b]) for b in set(blocks))]
            result = judge.exact(x, y, blocks)
            self.assertEqual(result["wins"], manual(x, y, blocks))
            self.assertEqual(result["permutations"], len(values))
            self.assertAlmostEqual(result["p"], np.mean(np.array(values) >= result["wins"]))
            if not blocks.any():
                self.assertEqual(result["wins"], judge.wins(x, y))
        self.assertEqual(judge.wins(x, y) + judge.wins(-x, y), y.sum() * (~y).sum())

    def test_perfect(self):
        y = np.array([1] * 9 + [0] * 6, bool)
        x = np.arange(len(y))[:, None, None] * np.ones((1, 2, 1000))
        a = judge.assess(x, y, np.array(["A"] * 15), [str(i) for i in range(15)])
        self.assertEqual(a["auc"], 1.)
        self.assertAlmostEqual(a["p"], 1 / math.comb(len(y), y.sum()))
        self.assertEqual(a["triples"]["wins"], 435.)
        self.assertEqual(a["by_half"], [1., 1.])
        json.dumps(a, allow_nan=False)

    def test_ties(self):
        y = np.array([1, 1, 0, 1, 0, 0], bool)
        x = np.ones(len(y))
        self.assertEqual(judge.exact(x, y, x)["auc"], .5)
        triple = judge.triples(x, y)
        self.assertAlmostEqual(triple["wins"], triple["n"] * triple["random"])

    def test_agree_roster(self):
        self.assertEqual([n for _, _, n in judge.roster()], [n for n, _ in volume.runs()])
        self.assertEqual(len(set(p for _, p in volume.runs())), 35)

    def test_derivative(self):
        volume.self_test()

    def test_batched_preprocessing(self):
        # A small nonlinear network with two channels, some background and a fixed mask.
        torch.manual_seed(372)
        proc = volume.Residual.__new__(volume.Residual)
        proc.index = torch.arange(0, 26)
        proc.basis = torch.linalg.qr(torch.randn(26, 4, dtype=torch.double))[0]
        proc.mean = torch.randn(26, dtype=torch.double)
        proc.scale = .75
        scan = torch.randn(5, 27, dtype=torch.double)
        scan[:, 4:7] = 0.
        residual = torch.zeros_like(scan)
        residual[:, proc.index] = proc.remove(scan) / proc.scale
        inputs = torch.stack([scan, residual], dim=1)
        w = torch.randn(54, 8, dtype=torch.double) / 4
        mu = torch.randn(8, dtype=torch.double)
        sd = torch.rand(8, dtype=torch.double) + 1.
        directions = torch.randn(512, 27, dtype=torch.double)
        def net(x):
            return (x.flatten(1) @ w).tanh()

        scores = volume.derivative(net, inputs, proc, mu, sd, directions)[2]
        for i, x in enumerate(scan):
            def direct(values):
                z = x.clone()
                z[x != 0] = values
                inside = (z[proc.index] - values.mean()) / values.std(correction=0)
                centered = inside - proc.mean
                res = torch.zeros_like(z)
                res[proc.index] = (centered - proc.basis @ (proc.basis.T @ centered)) / proc.scale
                code = (net(torch.stack([z, res])[None])[0] - mu) / sd
                return torch.nn.functional.normalize(code, dim=0)
            jac = torch.autograd.functional.jacobian(direct, x[x != 0])
            truth = torch.linalg.svdvals(jac)[:7].log2().sum()
            torch.testing.assert_close(scores[i, 0], truth, rtol=1e-8, atol=1e-8)


if __name__ == "__main__":
    unittest.main()

