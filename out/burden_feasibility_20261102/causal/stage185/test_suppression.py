"""Tests for stage 185's suppression.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \\
    python -m unittest out/burden_feasibility_20261102/causal/stage185/test_suppression.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suppression as SP  # noqa: E402


class Groups(unittest.TestCase):
    def test_share_groups(self):
        t1 = np.array([0.30, 0.30, 0.30, 0.05, 0.08])
        fl = np.array([0.25, 0.12, 0.05, 0.04, 0.20])
        ok, shared, one, ratio = SP.share_groups(t1, fl)
        np.testing.assert_array_equal(ok, [True, True, True, False, True])
        np.testing.assert_array_equal(shared, [True, False, False, False, False])  # .12/.30 < half
        np.testing.assert_array_equal(one, [False, True, True, False, True])
        self.assertAlmostEqual(ratio[0], 0.25 / 0.30)


class Spectrum(unittest.TestCase):
    def test_participation(self):
        rng = np.random.default_rng(0)
        iso = SP.participation(rng.normal(size=(5000, 10)))
        self.assertAlmostEqual(iso["pr"], 10, delta=0.5)
        self.assertEqual(iso["n90"], 9)
        one = SP.participation(np.outer(rng.normal(size=500), rng.normal(size=10)) + 1e-3 * rng.normal(size=(500, 10)))
        self.assertLess(one["pr"], 1.1)
        self.assertGreater(one["pr_standardized"], one["pr"] - 1e-9)


class Rules(unittest.TestCase):
    @staticmethod
    def cell(p, half=0.01):
        return {"point": p, "lo": p - half, "hi": p + half}

    def block(self, shared, one, n_shared=40, n_one=30):
        d = {w: {"readable": self.cell(0.0), "shared": self.cell(shared), "one_sided": self.cell(one)} for w in ("20", "64", "512")}
        return {"readable": 100, "shared": n_shared, "one_sided": n_one, "D": d}

    def test_u(self):
        self.assertEqual(SP.verdict_u(self.block(0.05, 0.0)), "suppression")
        self.assertEqual(SP.verdict_u(self.block(0.0, 0.06)), "by design")
        self.assertEqual(SP.verdict_u(self.block(0.02, 0.06)), "mixed")
        self.assertTrue(SP.verdict_u(self.block(0.0, 0.06, n_one=5)).startswith("mixed (one-sided"))
        self.assertTrue(SP.verdict_u(self.block(0.05, 0.0, n_shared=5)).startswith("not read"))

    def test_q(self):
        spec = lambda c64, c512, a64, a512: {"c64": {"pr": c64}, "c512": {"pr": c512}, "ae64": {"pr": a64}, "ae512": {"pr": a512}}  # noqa: E731
        self.assertEqual(SP.verdict_q(spec(8, 9, 10, 20))[0], "saturates")
        self.assertEqual(SP.verdict_q(spec(8, 16, 10, 20))[0], "both grow")
        self.assertEqual(SP.verdict_q(spec(8, 9, 10, 11))[0], "neither")
        self.assertEqual(SP.verdict_q(spec(8, 11, 10, 20))[0], "mixed")

    def test_rules_end_to_end_with_replica(self):
        m = {f"{k}{w}": self.cell(0.2) for k in ("c", "ae") for w in (20, 64, 512)}
        block = {**self.block(0.05, 0.0), "M": m, "spearman_d512_ratio": {"rho": 0.1, "p": 0.5},
                 "top": [{"measure": "ST1SV", "d512": 0.1, "ratio": 0.8, "image_t1": 0.3, "image_flair": 0.25}]}
        spec = {f"{k}{w}": {"pr": float(w if k == "ae" else 8), "n90": 5, "pr_standardized": 9.0}
                for k in ("c", "ae") for w in (20, 64, 512)}
        rep = {"whole": block, "own": block, "spectra": spec}
        with tempfile.TemporaryDirectory() as tmp:
            p, s181 = Path(tmp) / "score.json", Path(tmp) / "s181.json"
            p.write_text(json.dumps(rep))
            s181.write_text(json.dumps({"B": {"whole": {"M": m}, "own": {"M": m}}}))
            v = SP.rules(p, s181)
            self.assertEqual(v, {"replica": "holds", "U": "suppression", "Q": "saturates"})
            m2 = json.loads(json.dumps(m))
            m2["c64"]["point"] = 0.21
            s181.write_text(json.dumps({"B": {"whole": {"M": m2}, "own": {"M": m}}}))
            self.assertEqual(SP.rules(p, s181), {"replica": "fails"})


if __name__ == "__main__":
    unittest.main()
