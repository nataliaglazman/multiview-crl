"""Independent small checks for the radius control, direct reader and paired statistics."""

import json
import unittest

import numpy as np

import kernel269 as K
import score269 as R


class TestKernel(unittest.TestCase):
    def test_radius(self):
        rng = np.random.default_rng(42)
        tr = rng.normal(size=(14, 7))
        he = rng.normal(size=(3, 7))
        he[1] = tr.mean(0) + 7 * (he[0] - tr.mean(0))
        out = K.inputs(tr, he)
        np.testing.assert_array_equal(out["raw"], np.vstack([tr, he]))
        r, u = out["magnitude"], out["direction"]
        self.assertEqual(r.shape, (17, 1))
        np.testing.assert_allclose(u[-2], u[-3])
        np.testing.assert_allclose(r[-2], 7 * r[-3])
        np.testing.assert_allclose(r * u, (out["raw"] - tr.mean(0)) / (tr.std(0, ddof=1) + 1e-6))
        he[-1] *= 1000
        for key, val in K.inputs(tr, he).items():
            np.testing.assert_allclose(val[:-1], out[key][:-1])
        with self.assertRaises(ValueError):
            K.inputs(tr, tr.mean(0, keepdims=True))

    def test_against_explicit_refits(self):
        rng = np.random.default_rng(11)
        n = 16
        y = rng.normal(size=(n, 3)) + 4
        gammas, alphas = np.array([0.125, 1.0]), np.array([0.01, 0.4, 5])
        for width in (1, 9):
            x = rng.normal(size=(n + 4, width))
            pred, picks, scores = K.fit(x[:n], x[n:], y, gammas, alphas)
            z = (x - x[:n].mean(0)) / (x[:n].std(0) + 1e-12)
            dist = ((z[:, None] - z[None, :n]) ** 2).mean(2)
            errors, estimates = [], []
            for g in gammas:
                k = np.exp(-g * dist)
                k /= 1 - k[:n].mean()
                for a in alphas:

                    def refit(fit, test):
                        # Solve the uncentred system with an explicit unpenalised constant.
                        m = len(fit)
                        system = np.ones((m + 1, m + 1))
                        system[:m, :m] = k[fit][:, fit] + np.eye(m) * a
                        system[m, m] = 0
                        coeff = np.linalg.solve(system, np.vstack((y[fit], np.zeros((1, y.shape[1])))))
                        return k[test][:, fit] @ coeff[:-1] + coeff[-1]

                    rows = np.arange(n)
                    p = np.vstack([refit(np.delete(rows, i), [i]) for i in rows])
                    errors.append(((y - p) ** 2).sum(0))
                    estimates.append(refit(rows, np.arange(n, len(x))))
            best = np.argmin(errors, axis=0)
            np.testing.assert_array_equal(picks, np.divmod(best, len(alphas)))
            np.testing.assert_allclose(scores, np.min(errors, axis=0), atol=1e-9)
            np.testing.assert_allclose(
                pred, np.column_stack([estimates[i][:, j] for j, i in enumerate(best)]), atol=1e-9
            )

    def test_no_outer_label_leakage(self):
        rng = np.random.default_rng(5)
        x, y = rng.normal(size=(35, 4)), rng.normal(size=(35, 2))
        folds = R.C.T.fold_list(len(x))
        p, picks = K.predict(x, y, folds)
        y[folds[0]] *= -1e4
        q, more = K.predict(x, y, folds)
        np.testing.assert_allclose(q[folds[0]], p[folds[0]])
        np.testing.assert_array_equal(more[0], picks[0])

    def test_paired_statistics_and_report(self):
        result = {"subjects": {"train": 710, "heldout": 272}, "measures": 253}
        for table, n in R.S.COUNTS.items():
            result[table] = {"readable": n, **{step: {"original": b} for step, b in R.S.BASE[table].items()}}
        choices = np.zeros((5, 2, 229), dtype=int)
        rng = np.random.default_rng(22)
        points = rng.normal(size=(3, 2, 11, 229))
        scores = {}
        for i, seed in enumerate(R.S.P.SEEDS):
            for v in range(2):
                for j, step in enumerate(R.S.STEPS):
                    for k, arm in enumerate(R.ARMS):
                        scores[step, seed, v, arm] = (points[i, v] + j + k, choices)
        R.aggregate(result, scores)
        for table, cols in (("whole", slice(0, 192)), ("own", slice(192, 229))):
            r = result[table]
            expected = np.median(points[:, :, 0].mean(1), axis=0)[cols].mean()
            self.assertAlmostEqual(r["10k"]["raw"]["point"], expected)
            self.assertAlmostEqual(r["10k"]["raw"]["view"]["T1"], np.median(points[:, 0, 0], axis=0)[cols].mean())
            self.assertEqual(r["10k"]["raw"]["gamma"]["low"], 30 * r["readable"])
            for key in ("point", "lo", "hi"):
                self.assertAlmostEqual(r["10k"]["direction_minus_raw"][key], 1)
                self.assertAlmostEqual(r["earlier"]["magnitude"][key], -1)
        self.assertIn("direction minus raw", R.report(json.loads(json.dumps(result, allow_nan=False))))
        result["whole"]["10k"]["original"] += 0.001
        with self.assertRaises(ValueError):
            R.check(result)
