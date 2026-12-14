"""Tests for stage 149's read map: on a toy where crops are non-linear in their factors and a factor outside a crop is
a non-linear function of a factor inside it, step B's map pulls that factor into the crops' shared directions, and
the read map recovers every piece."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_map as M  # noqa: E402

R = M.R
PIECES = [{"signature": ["R1", "R2", "R3"], "factors": ["a"]}, {"signature": ["R1"], "factors": ["b"]},
          {"signature": ["R2"], "factors": ["c"]}, {"signature": ["R3"], "factors": ["e"]}]


def toy(seed=0, n=1000, k=0.25):
    """Factors a, b (linear in a), c, e (k of its sd from a**2); crops R1 {a, b}, R2 {a, c}, R3 {a, e} as cosines."""
    rng = np.random.default_rng(seed)
    a, c = rng.standard_normal(n), rng.standard_normal(n)
    b = 0.6 * a + 0.8 * rng.standard_normal(n)
    e = k * (a ** 2 - 1) / np.sqrt(2) + np.sqrt(1 - k * k) * rng.standard_normal(n)
    f = np.column_stack([a, b, c, e])

    def crop(cols, scales, m=30):
        w = rng.standard_normal((len(cols), m)) * np.array(scales)[:, None]
        return np.cos(f[:, cols] @ w + rng.uniform(0, 6.28, m)) + 0.05 * rng.standard_normal((n, m))

    crops = {"R1": crop([0, 1], [1.2, 0.5]), "R2": crop([0, 2], [1.5, 1.0]), "R3": crop([0, 3], [1.5, 1.0])}
    return f, crops, f @ np.linalg.qr(rng.standard_normal((4, 4)))[0]


def linear_residual(f, j, given):
    x = np.column_stack([np.ones(len(f)), f[:, given]]) if given else np.ones((len(f), 1))
    return f[:, j] - x @ np.linalg.lstsq(x, f[:, j], rcond=None)[0]


class ReadMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f, crops, code = toy()
        cls.zw = R.whiten(code, R.REVISIONS[1])
        cls.read, cls.step_b = {}, {}
        for r, y in crops.items():
            cls.read[r] = M.read_subspace(y, cls.zw)[0]
            _, rank = R.rrr_rank(cls.zw, y)
            cls.step_b[r] = R.subspace(cls.zw, y, rank)

    def test_read_ranks_and_overlaps(self):
        self.assertEqual({r: b.shape[1] for r, b in self.read.items()}, {"R1": 2, "R2": 2, "R3": 2})
        self.assertEqual(R.overlaps(self.read), {"R1-R2": 1, "R1-R3": 1, "R2-R3": 1})

    def test_step_b_pulls_in_a_factor_outside_the_crops(self):
        self.assertEqual(R.overlaps(self.step_b)["R1-R2"], 2)
        self.assertNotEqual(R.find_pieces(self.step_b, PIECES)[0].shape[1], 1)

    def test_read_pieces_read_their_factors(self):
        found = R.find_pieces(self.read, PIECES)
        self.assertEqual([d.shape[1] for d in found], [1, 1, 1, 1])
        for d, (j, given) in zip(found, ((0, []), (1, [0]), (2, [0]), (3, [0]))):
            r = abs(np.corrcoef((self.zw @ d)[:, 0], linear_residual(self.f, j, given))[0, 1])
            self.assertGreater(r, 0.95)

    def test_read_r2_matches_the_eigenvalues(self):
        _, r2, e, c = M.read_subspace(toy(seed=1)[1]["R3"], self.zw)
        from scipy.linalg import eigh

        vecs = eigh(e, c)[1]
        self.assertAlmostEqual(M.read_r2(vecs[:, 0], e, c), r2[0], places=6)

    def test_gate(self):
        def ceiling(a, b):
            return {"codes": [{"family": "CEILING_A", "recovered": a}, {"family": "CEILING_B", "recovered": b}]}

        self.assertEqual(M.gate(ceiling([1, 1, 1, 1, 0], [1, 1, 1, 1, 1])), ([1, 1, 1, 1, 0], True))
        self.assertFalse(M.gate(ceiling([1, 1, 1, 0, 0], [1, 1, 1, 1, 1]))[1])
        self.assertEqual(M.outcome(3, 4), "unresolved")
        self.assertEqual(M.outcome(2, 4), "it does not")
        self.assertEqual(M.outcome(4, 4, crop=True), "crop training gives the pieces")
        json.dumps(M.gate(ceiling([True] * 5, [True] * 5)))


if __name__ == "__main__":
    unittest.main()
