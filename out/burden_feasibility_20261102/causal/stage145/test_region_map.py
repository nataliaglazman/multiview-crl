"""Tests for stage 145's region map: on a linear code of independent factors, each region's subspace has the rank of its
factor set, and the pieces peeled from the overlaps read their factors."""

import unittest

import numpy as np
import region_map as R


def toy(seed=0, n=4000):
    """Four independent factors g, a, b, c; regions R1 {g, a}, R2 {g, b, c}, R3 {g, c}; a 6-unit linear code."""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((n, 4))
    sets = {"R1": [0, 1], "R2": [0, 2, 3], "R3": [0, 3]}
    ys = {r: f[:, s] @ rng.standard_normal((len(s), 20)) + 0.1 * rng.standard_normal((n, 20)) for r, s in sets.items()}
    code = f @ rng.standard_normal((4, 6)) + 1e-4 * rng.standard_normal((n, 6))
    return f, ys, code


PIECES = [{"signature": ["R1", "R2", "R3"], "factors": ["g"]}, {"signature": ["R2", "R3"], "factors": ["c"]},
          {"signature": ["R1"], "factors": ["a"]}, {"signature": ["R2"], "factors": ["b"]}]


class RegionMapTests(unittest.TestCase):
    def setUp(self):
        self.f, self.ys, code = toy()
        self.zw = R.whiten(code)
        self.bases = {}
        for r, y in self.ys.items():
            _, rank = R.rrr_rank(self.zw, y)
            self.bases[r] = R.subspace(self.zw, y, rank)

    def test_whiten_drops_empty_directions(self):
        self.assertEqual(self.zw.shape[1], 4)
        np.testing.assert_allclose(np.cov(self.zw, rowvar=False), np.eye(4), atol=1e-6)

    def test_revision_1_keeps_a_weak_real_direction(self):
        rng = np.random.default_rng(1)
        f = rng.standard_normal((2000, 3)) * np.array([10.0, 10.0, 0.5])  # the third factor holds 0.1% of the variance
        code = np.column_stack([f, f[:, 0] + f[:, 1]])  # one exactly empty direction
        self.assertEqual(R.whiten(code).shape[1], 2)
        self.assertEqual(R.whiten(code, R.REVISIONS[1]).shape[1], 3)
        kept = R.whiten(code, R.REVISIONS[1])
        self.assertGreater(max(abs(np.corrcoef(kept[:, k], f[:, 2])[0, 1]) for k in range(3)), 0.99)

    def test_ranks_match_factor_sets(self):
        self.assertEqual({r: b.shape[1] for r, b in self.bases.items()}, {"R1": 2, "R2": 3, "R3": 2})

    def test_overlaps(self):
        self.assertEqual(R.overlaps(self.bases), {"R1-R2": 1, "R1-R3": 1, "R2-R3": 2})

    def test_pieces_read_their_factors(self):
        found = R.find_pieces(self.bases, PIECES)
        self.assertEqual([d.shape[1] for d in found], [1, 1, 1, 1])
        for d, column in zip(found, (0, 3, 1, 2)):
            r = abs(np.corrcoef((self.zw @ d)[:, 0], self.f[:, column])[0, 1])
            self.assertGreater(r, 0.98)

    def test_missing_region_dimension_empties_the_piece(self):
        bases = dict(self.bases)
        bases["R1"] = R.peel(bases["R1"], bases["R2"])  # R1 without g: only a is left
        found = R.find_pieces(bases, PIECES)
        self.assertEqual(found[0].shape[1], 0)

    def test_family_and_seed(self):
        self.assertEqual(R.family("ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c10_20k_a100_s66.npz"), "AE10")
        self.assertEqual(R.family("x_abl_codebatch_predict1_c10_20k_a100_s66.npz"), "M10")
        self.assertEqual(R.family("x_abl_codebatch_predict1_c8_20k_a100_s6.npz"), "C8")
        self.assertEqual(R.family("x_abl_codebatch_predict1_c32_20k_a100_s76.npz"), "C32")
        self.assertEqual(R.family("floor_m10_s66.npz"), "FLOOR")
        self.assertEqual(R.family("ssl_crop4_restail_t104_causal_nofield_fixedpos_codebatch_c8x4_20k_a100_s81.npz"),
                         "CROP")
        self.assertEqual(R.family("floor_crop4_s81.npz"), "CROP_FLOOR")
        self.assertEqual(R.seed_of("x_c8_20k_a100_s14"), 14)


if __name__ == "__main__":
    unittest.main()
