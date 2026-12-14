"""Tests for stage 177's verify.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage177/test_verify.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnosis as DX  # noqa: E402
import verify as VF  # noqa: E402


class RankCV(unittest.TestCase):
    def test_ranks_lie_in_unit_interval_and_track_separability(self):
        rng = np.random.default_rng(0)
        n = 300
        y = (rng.random(n) < 0.3).astype(int)
        x = np.column_stack([y * 1.5 + rng.normal(size=n), rng.normal(size=(n, 4))])
        s, fold_auc = VF.rank_cv(x, y, seeds=(1, 2))
        self.assertTrue(((s > 0) & (s <= 1)).all())
        self.assertGreater(DX.auc(y, s), 0.8)
        self.assertGreater(fold_auc, 0.8)
        noise, _ = VF.rank_cv(rng.normal(size=(n, 5)), y, seeds=(1,))
        self.assertLess(abs(DX.auc(y, noise) - 0.5), 0.1)

    def test_ranking_within_folds_removes_a_scale_mismatch(self):
        """Two folds with the same separation but scores on different scales: pooling raw scores loses AUC, the
        within-fold ranks do not."""
        from scipy.stats import rankdata

        rng = np.random.default_rng(1)
        y = np.tile([0, 1], 200)
        s = y + rng.normal(size=400)
        fold = np.arange(400) < 200
        raw = np.where(fold, s * 10 + 30, s)  # one fold's model is shifted and stretched
        ranked = np.where(fold, rankdata(np.where(fold, raw, np.inf)) / 200, rankdata(np.where(fold, -np.inf, raw)) / 400)
        per_fold = np.mean([DX.auc(y[fold], raw[fold]), DX.auc(y[~fold], raw[~fold])])
        self.assertLess(DX.auc(y, raw), per_fold - 0.1)
        ranked = np.zeros(400)
        ranked[fold] = rankdata(raw[fold]) / 200
        ranked[~fold] = rankdata(raw[~fold]) / 200
        self.assertAlmostEqual(DX.auc(y, ranked), per_fold, delta=0.02)


class RuleC(unittest.TestCase):
    def block(self, a_point, a_lo, other_point=0.05, other_lo=0.01):
        d = lambda p, lo: {"contrastive": 0.2, "autoencoder": 0.15, "delta": {"point": p, "lo": lo, "hi": p + 0.05}}  # noqa: E731
        b = {"a_both_views": d(a_point, a_lo)}
        for v in ("b_linear", "c_fold_repeats", "d_heldout", "e_same_visit"):
            for view in VF.VIEWS:
                b[f"{v}|{view}"] = d(other_point, other_lo)
        return b

    def test_c(self):
        self.assertEqual(VF.verdict_c(self.block(0.06, 0.02)), "confirmed")
        self.assertEqual(VF.verdict_c(self.block(0.03, 0.01)), "partly")  # (a) under .05
        self.assertEqual(VF.verdict_c(self.block(0.06, 0.02, other_lo=-0.01)), "partly")
        self.assertEqual(VF.verdict_c(self.block(0.02, -0.01)), "not confirmed")


class Both(unittest.TestCase):
    def test_both_views_side_by_side(self):
        tr, he = np.arange(2 * 3 * 2).reshape(2, 3, 2), np.arange(2 * 2 * 2).reshape(2, 2, 2)
        rep = VF.both_rep(("code", 2, None, tr, he))
        self.assertEqual(rep[3].shape, (2, 3, 4))
        np.testing.assert_array_equal(rep[3][0], np.concatenate([tr[0], tr[1]], axis=1))
        np.testing.assert_array_equal(rep[3][0], rep[3][1])


class AmendmentA1(unittest.TestCase):
    def test_k_prime_survives_near_duplicate_views(self):
        """Two views closer on the training subjects than on new ones (as the contrastive code's): the old kernel
        collapses side by side, K' does not, and K' leaves a single view's reading about where it was."""
        import adni_anchors as A

        rng = np.random.default_rng(3)
        ntr, nhe, d = 400, 200, 20
        z = rng.normal(size=(ntr + nhe, d))
        y = (np.tanh(z[:, 0]) + 0.5 * z[:, 1] * z[:, 2] + 0.7 * rng.normal(size=ntr + nhe))[:, None]
        eps = np.r_[np.full(ntr, 0.05), np.full(nhe, 0.3)][:, None]
        t1, fl = z + eps * rng.normal(size=z.shape), z + eps * rng.normal(size=z.shape)
        tr, he = slice(0, ntr), slice(ntr, None)
        r2 = lambda p: 1 - ((y[he] - p) ** 2).sum() / ((y[he] - y[he].mean()) ** 2).sum()  # noqa: E731
        one = VF.predict_prime(t1[tr], t1[he], y[tr])
        two = VF.predict_prime(np.c_[t1, fl][tr], np.c_[t1, fl][he], y[tr])
        self.assertLess(r2(two["kernel_old"]), r2(one["kernel_old"]) - 0.2)  # the defect
        self.assertGreater(r2(two["kernel"]), r2(one["kernel"]) - VF.S_MARGIN)  # K' passes check S
        self.assertAlmostEqual(r2(one["kernel"]), r2(one["kernel_old"]), delta=0.03)
        np.testing.assert_allclose(one["kernel_old"], A.predict(t1[tr], t1[he], y[tr])["kernel"])

    def test_readout_swaps_and_restores(self):
        import adni_anchors as A

        with VF.readout(VF.predict_prime):
            self.assertIs(A.predict, VF.predict_prime)
        self.assertIs(A.predict, VF.ORIGINAL_PREDICT)

    def test_check_s_and_rule_c(self):
        self.assertTrue(VF.check_s(0.30, {"T1": 0.31, "FLAIR": 0.25})["pass"])
        self.assertFalse(VF.check_s(0.10, {"T1": 0.31, "FLAIR": 0.25})["pass"])
        b = RuleC().block(0.06, 0.02)
        b["S"] = {"c": VF.check_s(0.10, {"T1": 0.31, "FLAIR": 0.25})}
        self.assertEqual(VF.verdict_c(b), "not read (check S fails)")

    def test_freesurfer_vectors(self):
        raw = {"A": (1.0, {"x": 2.0, "y": 3.0}, {}), "B": (1.5, {"x": 2.5}, {}), "C": (1.2, {"x": 2.2, "y": 3.1}, {})}
        rows, m, k = VF.freesurfer_vectors(raw, ["x", "y"], ["A", "B", "C", "D"], min_share=0.9)
        self.assertEqual(k, 2)  # icv and x; y is missing for B
        self.assertEqual(rows, [0, 1, 2])
        np.testing.assert_array_equal(m[:, 1], [2.0, 2.5, 2.2])


if __name__ == "__main__":
    unittest.main()
