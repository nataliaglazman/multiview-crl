"""Run with PYTHONPATH=.:$S python -m unittest discover -s "$S" -p test298.py."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import KFold

import score298 as score
from read298 import contrasts, load, verdicts


class Test298(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boot = score.weights()

    def test_tasks(self):
        z = np.random.default_rng(19).normal(size=(1000, 8))
        folds = tuple(KFold(5, shuffle=True, random_state=0).split(z))
        t = score.paired_task(z, 0, folds)
        w, a, y = t["on"]
        wo, ao, yo = t["off"]
        np.testing.assert_array_equal(w, wo)
        self.assertTrue((a != ao).any())
        change = (y - a) - (yo - ao)
        self.assertAlmostEqual(abs(np.corrcoef(change, z[:, 3])[0, 1]), 1.0)
        np.testing.assert_allclose(
            score.fit(a, y, np.c_[w, z], folds, 3)[0],
            score.estimate_ate(a, y, np.c_[w, z], folds, learner="rbf", tabular_width=3)["ate"] - 1,
        )

    def test_crossed_resampling(self):
        x = np.random.default_rng(1).normal(size=(10, 100))
        rng = np.random.default_rng(298)
        draws = []
        for _ in range(10000):
            i = rng.integers(10, size=10)
            j = rng.integers(100, size=100)
            draws.append(x[np.ix_(i, j)].mean())
        np.testing.assert_allclose(score.interval(x, self.boot), [x.mean(), *np.percentile(draws, [2.5, 97.5])])
        np.testing.assert_allclose(score.interval(x[0], self.boot), score.interval(np.tile(x[0], (10, 1)), self.boot))

    def test_sensitivity(self):
        x = {(c, arm): np.zeros((100, 2)) for c in score.CONDITIONS for arm in score.CONTROLS}
        self.assertFalse(score.sensitivity(x, self.boot)[0])
        x["on", "seven"][:, 0] = 0.1
        self.assertTrue(score.sensitivity(x, self.boot)[0])
        x["off", "seven"][:, 0] = 0.04
        self.assertFalse(score.sensitivity(x, self.boot)[0])

    def test_scoring_layout(self):
        w = np.zeros((6, 3))
        t = {c: (w, np.zeros(6), np.zeros(6)) for c in score.CONDITIONS}
        fake = {("h", 9, 6, "T1"): np.full((6, 9), 2.0)}
        with patch.multiple(
            score, create=True, studies=[t], folds=(), mode="codes", z=np.ones((6, 8)), codes=fake
        ), patch.object(score, "fit", return_value=(0.01, 0.003)) as fit:
            rows = score.score_task(0)
            self.assertEqual(rows[1], ("on", 1, "h", 9, 6, "T1", 0, 0.01, 0.003))
            for i, call in enumerate(fit.call_args_list):
                _, _, x, _, n = call.args
                self.assertEqual(n, 3 + i % 2)
                np.testing.assert_array_equal(x[:, n:], fake["h", 9, 6, "T1"])
                if i % 2:
                    np.testing.assert_equal(x[:, 3], 1.0)

    def test_contrasts(self):
        data = {
            (c, g, b, w, "T1"): np.full((10, 100, 2), 0.1)
            for c in score.CONDITIONS
            for g in (0, 1)
            for b in ("h", "l")
            for w in (9, 11)
        }
        data["on", 0, "l", 9, "T1"] += 0.07
        data["off", 0, "l", 9, "T1"] += 0.03
        data["on", 0, "l", 11, "T1"] += 0.01
        r = contrasts(data, "T1")
        for k, expected in {
            "D_9": 0.04,
            "D_given_9": 0,
            "removed_9": 0.04,
            "D9_minus_D11": 0.03,
            "L9_minus_L11_on": 0.06,
        }.items():
            np.testing.assert_allclose(r[k], expected)

    def test_verdicts(self):
        keys = ["D_9", "G_on_9", "G_off_9", "removed_9", "D_given_9", "D9_minus_D11", "L9_minus_L11_on"]
        ci = {v: {k: (0.03, 0.01, 0.05) for k in keys} for v in score.VIEWS}
        for v in score.VIEWS:
            ci[v]["D_given_9"] = (0, -0.01, 0.01)
        self.assertEqual(
            verdicts(ci)[:3],
            ["R1 supported", "Off gap negligible at 9 units: False", "R2 removed by supplying the spot"],
        )
        ci["T1"]["D_given_9"] = (0, -0.02, 0.01)
        self.assertEqual(verdicts(ci)[2], "R2 unresolved")
        ci["T1"]["G_on_9"] = (0, -0.03, 0.03)
        self.assertEqual(verdicts(ci)[0], "R1 unresolved")
        for v in score.VIEWS:
            ci[v]["D_9"] = (-0.03, -0.05, -0.01)
        self.assertEqual(verdicts(ci)[0], "R1 reversed")
        ci["T1"]["D_9"] = (0, -0.01, 0.01)
        self.assertIn("excluded", verdicts(ci)[0])

    def test_incomplete_or_duplicate_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "controls.csv"
            for count in (1, 2):
                with path.open("w") as f:
                    output = csv.writer(f)
                    output.writerow(["condition", "arm", "task", "error", "clipped"])
                    output.writerows([["on", "seven", 0, 0.2, 0]] * count)
                with self.assertRaisesRegex(ValueError, "incomplete" if count == 1 else "duplicate"):
                    load(path, True)


if __name__ == "__main__":
    unittest.main()
