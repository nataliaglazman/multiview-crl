import tempfile
import unittest
from pathlib import Path

import numpy as np

import memorisation as M


class Statistic(unittest.TestCase):
    def test_pooled_r2_ignores_offsets(self):
        rng = np.random.default_rng(0)
        y = rng.standard_normal((200, 4))
        self.assertAlmostEqual(M.pooled_r2(y, y + 3.0), 1.0)
        self.assertLess(abs(M.pooled_r2(y, np.zeros_like(y))), 1e-12)

    def test_folds_cover_and_balance(self):
        labels = M.fold_labels(1121)
        counts = np.bincount(labels)
        self.assertEqual(counts.sum(), 1121)
        self.assertLessEqual(counts.max() - counts.min(), 1)

    def test_agreement_sees_shared_and_not_independent_views(self):
        rng = np.random.default_rng(1)
        z = rng.standard_normal((400, 6))
        same = np.stack([z + 0.1 * rng.standard_normal(z.shape), z + 0.1 * rng.standard_normal(z.shape)])
        apart = rng.standard_normal((2, 400, 6))
        self.assertGreater(M.agreement(same), 0.95)
        self.assertLess(abs(M.agreement(apart)), 0.05)

    def test_training_sets_match_the_new_set_in_size(self):
        rng = np.random.default_rng(2)
        part_train, part_new = rng.standard_normal((2, 900, 5)), rng.standard_normal((2, 300, 5))
        a_train, a_new = M.cross_view(part_train, part_new, draws=2)
        self.assertLess(abs(a_train), 0.05)
        self.assertLess(abs(a_new), 0.05)


class Scenarios(unittest.TestCase):
    """The statistic on simulated codes at a smaller n: each own part reads as built."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        n_train, n_new = 700, 350
        labels = M.fold_labels(n_train)
        cls.rows = {s: M.measure(M.simulated_codes(s, rng, n_train=n_train, n_new=n_new), labels)
                    for s in ("noise", "real", "memorised")}

    def test_noise_agrees_nowhere(self):
        for r in self.rows["noise"].values():
            self.assertLess(abs(r["own"]["train"]), 0.05)
            self.assertLess(abs(r["own"]["new"]), 0.05)

    def test_real_content_agrees_for_new_subjects_too(self):
        for r in self.rows["real"].values():
            self.assertGreater(r["own"]["new"], 0.15)
            self.assertLess(abs(r["own"]["drop"]), 0.08)

    def test_memorised_part_agrees_for_training_subjects_only(self):
        for r in self.rows["memorised"].values():
            self.assertGreater(r["own"]["drop"], 0.2)
            self.assertGreater(r["memorised_share"], 0.8)
        self.assertEqual(M.verdict_m(self.rows["memorised"], 0.05), "memorised")
        self.assertEqual(M.verdict_m(self.rows["real"], 0.05), "not memorised")

    def test_the_shared_part_is_most_of_each_code(self):
        for scenario in ("noise", "real", "memorised"):
            for r in self.rows[scenario].values():
                self.assertGreater(np.mean(r["cross_seed"]), 0.5)


class Rules(unittest.TestCase):
    @staticmethod
    def rows(drops, shares):
        return {str(i): {"own": {"drop": d}, "memorised_share": s} for i, (d, s) in enumerate(zip(drops, shares))}

    def test_verdicts(self):
        self.assertEqual(M.verdict_m(self.rows([0.3, 0.2, 0.25], [0.9, 0.6, 0.7]), 0.05), "memorised")
        self.assertEqual(M.verdict_m(self.rows([0.3, 0.2, 0.25], [0.9, 0.4, 0.7]), 0.05), "partly")
        self.assertEqual(M.verdict_m(self.rows([0.3, 0.01, 0.25], [0.9, 0.9, 0.7]), 0.05), "partly")
        self.assertEqual(M.verdict_m(self.rows([0.01, 0.02, -0.01], [np.nan] * 3), 0.05), "not memorised")
        self.assertEqual(M.verdict_m(self.rows([0.3, 0.2, 0.25], [np.nan, 0.9, 0.9]), 0.05), "partly")

    def test_d_star_is_family_wise(self):
        run = lambda *d: {str(i): {"own": {"drop": x}} for i, x in enumerate(d)}  # noqa: E731
        sim = {"cells": [{"scenario": "real", "runs": [run(0.0, 0.05, 0.01)] * 20},
                         {"scenario": "memorised", "runs": [run(0.4, 0.4, 0.4)] * 20}]}
        self.assertAlmostEqual(M.d_star(sim), 0.05)

    def test_gate_a(self):
        self.assertTrue(M.gate_a(self.rows([0.01, 0.2, 0.0], [0] * 3), 0.05))
        self.assertFalse(M.gate_a(self.rows([0.1, 0.2, 0.0], [0] * 3), 0.05))


class Loading(unittest.TestCase):
    def test_seeds_must_share_their_subjects(self):
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as d:
            paths = {}
            for seed, first in ((1, "a0"), (2, "b0")):
                ids = np.array([first, "a1", "a2"])
                p = Path(d) / f"s{seed}.npz"
                np.savez(p, ids_train=ids, ids_val=np.array(["v0"]), ids_test=np.array(["t0"]),
                         code_train=rng.standard_normal((2, 3, 4)), code_val=rng.standard_normal((2, 1, 4)),
                         code_test=rng.standard_normal((2, 1, 4)))
                paths[seed] = str(p)
            with self.assertRaises(SystemExit):
                M.load_group(paths)
            codes, sizes = M.load_group({1: paths[1]})
            self.assertEqual(sizes, (3, 2))
            self.assertEqual(codes[1][1].shape, (2, 2, 4))


if __name__ == "__main__":
    unittest.main()
