import unittest

import numpy as np
from sklearn.linear_model import Ridge

import panel_check
import readers270 as R


class Readers(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(270)
        self.x = rng.normal(size=(23, 6))
        self.z = rng.normal(size=(5, 6))
        self.y = np.column_stack((self.x[:, 0] ** 2 + 4, self.x[:, 3] + rng.normal(size=23)))

    def test_kernel_against_explicit_refits(self):
        def refit(k, train, out, alpha):
            a = k[np.ix_(train, train)] + np.eye(len(train)) * alpha
            system = np.ones((len(train)+1, len(train)+1))
            system[:-1, :-1], system[-1, -1] = a, 0
            coef = np.linalg.solve(system, np.vstack([self.y[train], np.zeros((1, 2))]))
            return k[np.ix_(out, train)] @ coef[:-1] + coef[-1]

        x = np.vstack([self.x, self.z])
        n = len(self.y)
        for mix in (1.0, 0.5):
            gram = mix * panel_check.rbf(x, x, .2) + (1 - mix) * (x @ x.T)
            centered, new = R.centered(gram[:n,:n], gram[n:,:n])
            gram /= np.trace(gram[:n,:n])/n - gram[:n,:n].mean()
            penalties = np.array([.001, .1, 1., 10.])
            pred, error, best = R.fit_kernel(centered, new, self.y, penalties)
            rows = np.arange(n)
            loo = [np.vstack([refit(gram, np.delete(rows, i), [i], a) for i in rows]) for a in penalties]
            errors = np.sum((np.stack(loo) - self.y)**2, axis=1)
            np.testing.assert_allclose(error, errors.min(0), rtol=1e-8)
            for j, idx in enumerate(errors.argmin(0)):
                self.assertEqual(best[j], idx)
                expected = refit(gram, rows, np.arange(n, len(x)), penalties[idx])
                np.testing.assert_allclose(pred[:, j], expected[:, j], atol=1e-9)

    def test_linear_scale(self):
        x, z = R.T.standardize(self.x, self.z)
        k, cross = R.centered(x @ x.T, z @ x.T)
        pred, _, _ = R.fit_kernel(k, cross, self.y, np.array([3/x.shape[1]]))
        np.testing.assert_allclose(pred, Ridge(alpha=3).fit(x, self.y).predict(z), atol=1e-9)

    def test_original_and_wide(self):
        folds = R.T.fold_list(len(self.x))
        pred, settings = R.cross_fit(self.x, self.y, folds)
        _, base = R.RC.cross_predict(self.x, self.y, folds, standardize_y=False)
        np.testing.assert_allclose(base["kernel"], pred["original"], atol=1e-9)
        reference = R.W.make_predict_k(R.GRID)
        for held in folds:
            fit = np.setdiff1d(np.arange(len(self.x)), held)
            x, z = R.T.standardize(self.x[fit], self.x[held])
            wide = reference(x, z, self.y[fit])
            np.testing.assert_allclose(wide["linear"], pred["linear"][held], atol=1e-9)
            np.testing.assert_allclose(wide["kernel"], pred["wide"][held], atol=1e-9)
        for key, arr in settings.items():
            self.assertEqual(arr.shape, (5, 2))
            self.assertTrue(np.all((arr >= 0) & (arr < len(R.GRIDS[key]))))

    def test_no_outer_label_usage(self):
        folds = R.T.fold_list(len(self.x))
        a, _ = R.cross_fit(self.x, self.y, folds)
        self.y[folds[0]] += 20
        b, _ = R.cross_fit(self.x, self.y, folds)
        for m in R.METHODS:
            np.testing.assert_allclose(a[m][folds[0]], b[m][folds[0]], atol=1e-10)

    def test_overlap_refused(self):
        with self.assertRaisesRegex(ValueError, "partition"):
            R.cross_fit(self.x, self.y, [np.arange(10), np.arange(9, 23)])
