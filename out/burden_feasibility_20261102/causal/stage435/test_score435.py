"""Artificial scores, with the original group assignments and paired draw code."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import score435 as S


class TestScore(unittest.TestCase):
    def test_thirds(self):
        main, groups = S.weights()
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            (folder / "reads").mkdir()
            (folder / "bias").mkdir()
            x = np.ones((1001, 516))
            x[:, :253] = .70
            for i, k in enumerate(S.THIRDS):
                x[:, 253:506][:, groups[k]] -= .3 - i * .1
            np.save(folder / "reads/M42_side.npy", x)
            bias = np.full((1001, 253), .43)
            np.savez(folder / "bias/M42_0_side.npz", usual=bias, bias=bias-.1, price=bias+.1)
            z = S.read(folder, "M42", "side", main, groups, bias+.1)
            for k, target in dict(R2=.30, own192=.20, faint=.1, middle=.2, strong=.3, bias=.43, gentler=.33).items():
                np.testing.assert_allclose(z[k], target)

    def test_paired(self):
        x = np.random.default_rng(1).normal(size=(3, 1001))
        x[:, 0] = [0, -.01, .01]
        def arm(faint, middle, strong, bias):
            return {k: x + v for k, v in dict(faint=faint, middle=middle, strong=strong, bias=bias).items()}
        a = dict(A=arm(.096,.18,.26,.48), C=arm(.101,.19,.26,.47), R=arm(.108,.185,.26,.46), M=arm(.129,.20,.27,.45))
        result = S.compare(a)
        self.assertAlmostEqual(result['MR']['faint']['lo'], .021)
        spread = dict(M=[.6]*3, R=[1.]*3)
        self.assertTrue(all(S.evaluate(result, spread).values()))
        result['M']['faint']['mean'] = .1159
        self.assertFalse(S.evaluate(result, spread)['primary'])
        self.assertFalse(S.evaluate(result, spread)['fix'])


if __name__ == "__main__":
    unittest.main()
