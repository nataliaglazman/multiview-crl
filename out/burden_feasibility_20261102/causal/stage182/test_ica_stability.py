"""Tests for stage 182's ica_stability.py (torch-free; synthetic arrays only).

    PYTHONPATH=out/burden_feasibility_20261102/causal/stage182 python -m unittest -q \
        out/burden_feasibility_20261102/causal/stage182/test_ica_stability.py
"""

import unittest

import numpy as np

import ica_stability as S


def two_codes(rng, n, sources, noise=0.05, units=12):
    """Two well-conditioned random linear mixes of the same sources, plus a little reading noise."""
    return [S.standardize(sources @ S.mixing(rng, sources.shape[1], units))
            + noise * rng.standard_normal((n, units)) for _ in range(2)]


class Statistic(unittest.TestCase):
    def test_rank_unit_gives_spearman(self):
        from scipy.stats import spearmanr

        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 3))
        x[:, 1] = np.exp(x[:, 0]) + 0.1 * rng.standard_normal(200)
        r = S.rank_unit(x)
        self.assertAlmostEqual(float(r[:, 0] @ r[:, 1]), spearmanr(x[:, 0], x[:, 1])[0], places=10)

    def test_match_is_one_to_one_and_sorted(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal((300, 5))
        perm = [3, 0, 4, 1, 2]
        b = -a[:, perm] + 0.01 * rng.standard_normal((300, 5))
        values, i, j = S.match(S.rank_unit(a), S.rank_unit(b))
        self.assertTrue(np.all(np.diff(values) <= 1e-12))
        self.assertEqual(sorted(i.tolist()), list(range(5)))
        self.assertEqual({(int(x), int(y)) for x, y in zip(i, j)}, {(p, k) for k, p in enumerate(perm)})
        self.assertGreater(values.min(), 0.99)

    def test_planted_non_gaussian_sources_reproduce_across_mixes(self):
        # n large enough that one half recovers every source: this tests the machinery; power at ADNI's n is the
        # simulation's question (at 750 per half the skewed source reads only .55-.88)
        rng = np.random.default_rng(2)
        n, n_train = 3000, 2200
        planted = np.stack([S.standardize(rng.laplace(size=n)), S.standardize(rng.gamma(2.0, size=n)),
                            S.standardize(rng.uniform(size=n)), S.standardize(rng.laplace(size=n))], 1)
        sources = np.hstack([planted, rng.standard_normal((n, 8))])
        a, b = two_codes(rng, n, sources)
        for design in ("same", "halves"):
            result, extras = S.pair(a[:n_train], a[n_train:], b[:n_train], b[n_train:], design, rng, rotations=100)
            counts = ([result["ica_count"]] if design == "same"
                      else [x["ica_count"] for x in result["assignments"]])
            read = sources[n_train:] if design == "same" else sources
            found = S.recovered(list(zip(extras, counts)), read, 4)
            self.assertEqual([sorted(f) for f, _, _ in found], [[0, 1, 2, 3]] * len(found), design)
            self.assertGreaterEqual(result["ica_count"], 4, design)

    def test_gaussian_sources_do_not_reproduce_when_fits_share_no_subject(self):
        rng = np.random.default_rng(3)
        n, n_train = 1500, 1100
        counts = []
        for _ in range(4):
            a, b = two_codes(rng, n, rng.standard_normal((n, 12)))
            result, _ = S.pair(a[:n_train], a[n_train:], b[:n_train], b[n_train:], "halves", rng, rotations=100)
            counts.append(result["ica_count"])
        self.assertLessEqual(sum(counts), 1)

    def test_recovered_sorts_pairs_into_sources_curves_and_neither(self):
        rng = np.random.default_rng(7)
        n = 500
        z = rng.standard_normal((n, 2))
        h = S.standardize(z[:, 1:2] ** 2)
        scores = lambda: np.stack([z[:, 0], h[:, 0], rng.standard_normal(n)], 1)  # noqa: E731
        ua = S.rank_unit(scores() + 0.05 * rng.standard_normal((n, 3)))
        ub = S.rank_unit(scores() + 0.05 * rng.standard_normal((n, 3)))
        ia = ib = np.arange(3)
        (found, curves, false), = S.recovered([((ua, ub, ia, ib), 3)], z, 1, h)
        self.assertEqual((sorted(found), curves, false), ([0], 1, 1))

    def test_rotation_null_threshold_is_above_its_mean(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((400, 10))
        means, tops = S.rotation_null(x, x @ S.orthogonal(10, rng), rng, rotations=50)
        self.assertTrue(np.all(tops >= means))
        self.assertLess(float(means.mean()), 0.6)

    def test_effective_rank_drops_a_copied_unit(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((300, 5))
        x = np.hstack([x, x[:, :1]])
        self.assertEqual(S.effective_rank(x), 5)

    def test_halves_are_disjoint_and_cover(self):
        h1, h2 = S.halves(1121)
        self.assertEqual(len(np.intersect1d(h1, h2)), 0)
        self.assertEqual(len(h1) + len(h2), 1121)

    def test_cross_r2_is_near_one_for_a_rotation(self):
        rng = np.random.default_rng(6)
        x = rng.standard_normal((600, 4))
        y = x @ S.orthogonal(4, rng)
        self.assertGreater(S.cross_r2(x[:400], x[400:], y[:400], y[400:]), 0.999)


if __name__ == "__main__":
    unittest.main()
