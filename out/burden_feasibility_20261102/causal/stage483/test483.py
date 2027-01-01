import unittest
import numpy as np
from score483 import fit_kernel, predict, projections, metrics, schedules


class AnalysisTests(unittest.TestCase):
    def test_loo_and_pred(self):
        r = np.random.default_rng(483)
        x, y = r.normal(size=(18, 7)), r.normal(size=(18, 3)) + 3
        k = x @ x.T
        for gram in [k, np.exp(-.05*((x[:, None]-x[None])**2).sum(2))]:
            pred, loss, idx = fit_kernel(gram[:16, :16], gram[16:, :16], y[:16])
            h = np.eye(16) - np.ones((16,16))/16
            lambdas = np.linalg.eigvalsh(h @ gram[:16,:16] @ h)[-1] * np.logspace(-7, 1, 25)
            def solve(rows, query, penalty):
                a = gram[np.ix_(rows, rows)] + np.eye(len(rows))*penalty
                b = np.ones((len(rows),1))
                params = np.linalg.solve(np.block([[a,b],[b.T, np.zeros((1,1))]]),
                                         np.vstack([y[rows], np.zeros((1,3))]))
                return gram[np.ix_(query,rows)] @ params[:-1] + params[-1]
            rows = np.arange(16)
            loo = np.asarray([np.vstack([solve(rows[rows != i], [i], p) for i in rows])
                              for p in lambdas])
            errors = np.mean((loo-y[:16])**2, 1)
            np.testing.assert_allclose(errors.min(0), loss, atol=1e-7)
            for i, j in enumerate(idx):
                np.testing.assert_allclose(solve(rows, [16,17], lambdas[j])[:,i], pred[:,i], atol=1e-7)

    def test_nonlinear(self):
        x = np.random.default_rng(91).uniform(-1,1,(200,2))
        y = x**2 - 1/3
        (l, g), _ = predict(x[:120], y[:120], x[120:])
        self.assertLess(np.mean((g-y[120:])**2), .01*np.mean((l-y[120:])**2))

    def test_orthogonal(self):
        r = np.random.default_rng(8)
        y, a = r.normal(size=(15,8)), r.normal(size=(8,8))
        m = projections(y, (y, y*0), a, np.ones(8))
        self.assertAlmostEqual(m[:, 5].sum(), m[0, 0])
        np.testing.assert_allclose(m[:, 7], 0)
        np.testing.assert_allclose(m[:, 6], m[:,8])
        pred = metrics(y[:, :5], (y[:, :5], y[:, :5]*0), y)
        np.testing.assert_allclose(pred[:, 3]-pred[:, 0], (y[:,5:]**2).sum(1))

    def test_splits(self):
        ids = np.arange(1121,1393)
        held = ids[:54]
        for _, fit in schedules(np.arange(710), ids, held, 1):
            self.assertFalse(np.isin(held, fit).any())

    def test_full_summary(self):
        import tempfile
        import json
        from pathlib import Path
        import score483 as s
        from unittest.mock import patch
        rng = np.random.default_rng(483)
        x = rng.normal(size=(1552, 72))
        z = np.stack([x, x + .4*rng.normal(size=x.shape)])
        tr, people, folds = np.arange(710), np.arange(1121,1393), np.array_split(np.arange(272), 5)
        with tempfile.TemporaryDirectory() as tmp, patch.object(s, "DIMS", (64,)), patch.object(s, "SIZES", (218,)), patch.object(s, "GAMMAS", (.1,)):
            runs = [s.worker(z, tr, people, ix, j) for j, ix in enumerate(folds)]
            s.summarize(runs*2, dict.fromkeys(s.NETS, z), tr, people, folds, Path(tmp), verify=False)
            rep = json.loads((Path(tmp)/"results.json").read_text())
            self.assertGreater(rep["original"]["scores"]["full"]["mean"]["linear"][0], .8)
            self.assertLess(rep["agnostic"]["scores"]["shuffle"]["mean"]["linear"][0], .03)
