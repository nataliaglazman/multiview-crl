"""Tests for stage 107's width_estimators.py on curved synthetic codes of known width.

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python -m unittest discover -s out/burden_feasibility_20261102/causal/stage107 -p 'test_*.py'
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import width_estimators as WE  # noqa: E402


def curved_codes(n, latents, units, noise, rng, scale=1.5):
    """(2, n, units): ``latents`` shared numbers embedded on a curved surface (random sine features), plus each view's
    own noise. A linear count of shared directions sees far more than ``latents``."""
    c = rng.uniform(-1, 1, (n, latents))
    w = rng.normal(0, scale, (latents, units))
    b = rng.uniform(0, 2 * np.pi, units)
    s = np.sin(c @ w + b)
    return np.stack([s + noise * rng.standard_normal((n, units)) for _ in range(2)])


def linear_count(codes, fit, threshold=0.8):
    """Held-out canonical correlations above ``threshold`` (the stage 106 count, without intervals)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "causal" / "stage106"))
    import adni_audit

    model = adni_audit.fit_cca(codes[:, :fit])
    return int((adni_audit.corr_columns(*adni_audit.variates(model, codes[:, fit:])) > threshold).sum())


def flat_codes(n, latents, units, noise, rng):
    """(2, n, units): ``latents`` shared numbers mixed linearly into ``units``, plus each view's own noise."""
    c = rng.standard_normal((n, latents))
    s = c @ rng.standard_normal((latents, units))
    return np.stack([s + noise * rng.standard_normal((n, units)) for _ in range(2)])


class Flat(unittest.TestCase):
    """With no curvature every estimator must read the latent count."""

    @classmethod
    def setUpClass(cls):
        cls.latents = 3
        codes = flat_codes(1412, cls.latents, 12, 0.1, np.random.default_rng(0))
        cls.fit, cls.read = WE.standardize(codes[:, :1016], codes[:, 1016:])
        both = np.concatenate([cls.fit, cls.read], axis=1)
        cls.m, cls.e = (both[0] + both[1]) / 2, (both[0] - both[1]) / 2

    def test_e1(self):
        out = WE.e1(self.fit, self.read, k_max=6, steps=1500)
        self.assertEqual(out["reading"], self.latents)
        self.assertEqual(len(out["r2"]), 6)

    def test_e2(self):
        out = WE.e2(self.m, self.e)
        self.assertEqual(out["reading"], self.latents)

    def test_e3(self):  # at low noise (noise .1 inflates TwoNN to about 3.9 here, a known weakness)
        codes = flat_codes(1412, self.latents, 12, 0.02, np.random.default_rng(0))
        out = WE.e3((codes[0] + codes[1]) / 2)
        self.assertLess(abs(out["twonn"] - self.latents), 0.25)
        self.assertLess(abs(out["levina_bickel"] - self.latents), 0.25)


class Curved(unittest.TestCase):
    """A gently curved surface: the linear count overshoots, the bottleneck does not."""

    @classmethod
    def setUpClass(cls):
        cls.latents = 3
        cls.codes = curved_codes(1412, cls.latents, 12, 0.05, np.random.default_rng(0), scale=0.7)
        cls.fit, cls.read = WE.standardize(cls.codes[:, :1016], cls.codes[:, 1016:])

    def test_linear_count_overshoots(self):
        self.assertGreaterEqual(linear_count(self.codes, 1016), self.latents + 3)

    def test_e1(self):
        out = WE.e1(self.fit, self.read, k_max=6, steps=3000)
        self.assertIn(out["reading"], (self.latents, self.latents + 1))

    def test_shapes(self):
        errors, losses = WE.bottleneck_errors(self.fit[:, :300], self.read[:, :100], 2, steps=50, restarts=3)
        self.assertEqual(errors.shape, (2, 100))
        self.assertEqual(losses.shape, (2, 2, 3))


class Rules(unittest.TestCase):
    def report(self, value, drawn=None):
        rows = {}
        for prefix, width in (("m", 8), ("w", 10), ("w", 16), ("w", 24), ("w", 32)):
            for s in range(3):
                x = value(width)
                rows[f"{prefix}{width}_s{s}"] = {"matched": {"E1": {"reading": x}, "E2": {"reading": x},
                                                             "E3": {"twonn": x, "levina_bickel": x}}}
        for s in range(3):
            if drawn is not None:
                rows[f"d13_s{s}"] = {"matched": {"E1": {"reading": drawn}, "E2": {"reading": drawn},
                                                 "E3": {"twonn": drawn, "levina_bickel": drawn}}}
        return rows

    def test_trusted_fails_unresolved(self):
        r1 = WE.rule_r1(WE.medians(self.report(lambda w: 7), "mw"))
        self.assertEqual(set(r1.values()), {"trusted"})
        r1 = WE.rule_r1(WE.medians(self.report(lambda w: 7 + (w - 10) / 5), "mw"))  # 32 units: 11.4
        self.assertEqual(set(r1.values()), {"fails"})
        r1 = WE.rule_r1(WE.medians(self.report(lambda w: 7 + (w >= 24) * 1.5), "mw"))  # 8.5 at 24 and 32
        self.assertEqual(set(r1.values()), {"unresolved"})

    def test_r2(self):
        report = self.report(lambda w: 7, drawn=10)
        self.assertEqual(WE.rule_r2(report, ["E1"])["E1"]["verdict"], "tracks")
        report = self.report(lambda w: 7, drawn=7)
        self.assertEqual(WE.rule_r2(report, ["E1"])["E1"]["verdict"], "stuck")


if __name__ == "__main__":
    unittest.main()
