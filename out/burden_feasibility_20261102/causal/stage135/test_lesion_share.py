"""Tests for stage 135's lesion_share.py (toy arrays only).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest \
        out/burden_feasibility_20261102/causal/stage135/test_lesion_share.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lesion_share as L  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]


class Augment(unittest.TestCase):
    def test_added_columns_look_like_one_more_unit(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(500, 8)) * np.arange(1, 9)
        out = L.augment(x, rng.normal(5, 3, size=(500, 2)))
        np.testing.assert_array_equal(out[:, :8], x)
        unit = np.sqrt(np.mean(x.std(0) ** 2))
        np.testing.assert_allclose(out[:, 8:].std(0), unit)
        np.testing.assert_allclose(out[:, 8:].mean(0), 0, atol=1e-12)

    def test_variants(self):
        rng = np.random.default_rng(1)
        x, z, own, noise = (rng.normal(size=(300, k)) for k in (8, 7, 7, 7))
        v = L.variants(x, z, own, NAMES, noise)
        self.assertIs(v["code"], x)
        widths = {s: a.shape[1] for s, a in v.items()}
        self.assertEqual(widths, {"code": 8, "+noise1": 9, "+noise6": 14, "+noise7": 15, "+burden": 9,
                                  "+burden_own": 9, "+others": 14, "+all": 15})
        # the burden column is burden, standardized and rescaled
        self.assertAlmostEqual(abs(np.corrcoef(v["+burden"][:, 8], z[:, 2])[0, 1]), 1.0)
        self.assertAlmostEqual(abs(np.corrcoef(v["+burden_own"][:, 8], own[:, 2])[0, 1]), 1.0)
        others = v["+others"][:, 8:]
        for k, j in enumerate([0, 1, 3, 4, 5, 6]):
            self.assertAlmostEqual(abs(np.corrcoef(others[:, k], z[:, j])[0, 1]), 1.0)


class Rules(unittest.TestCase):
    def test_share_and_verdict(self):
        summary = {"oracle factors": {"bias": 0.0}, "tabular": {"bias": 0.6}, "unadjusted": {"bias": 1.1}}
        for n in NAMES:
            summary[f"true factors | without {n}"] = {"bias": 0.03 if n == "burden" else 0.01}
        # autoencoder +noise1 .20, +burden .16, contrastive +noise1 .08: B = .04 / .12 = .33
        for _, ae, _, ref, _, seeds in L.GROUPS:
            for s in seeds:
                for view in L.VIEWS:
                    for w in L.SETS:
                        summary[f"{ae}_s{s} / {view} | {w}"] = {"bias": {"+burden": 0.16, "+others": 0.12,
                                                                         "+all": 0.02}.get(w, 0.20)}
                        summary[f"{ref}_s{s} / {view} | {w}"] = {"bias": 0.02 if w == "+all" else 0.08}
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "effects.json").write_text(json.dumps({
                "summary": summary, "names": NAMES,
                "replica": {"largest_ate_gap": 0.0, "largest_truth_gap": 0.0, "missing": [], "passes": True}}))
            rep = L.rules(Path(tmp))
        for row in rep["B"].values():
            self.assertAlmostEqual(row["G"], 0.12)
            self.assertAlmostEqual(row["B"], 0.04 / 0.12)
            self.assertAlmostEqual(row["R_others"], 0.08 / 0.12)
        self.assertEqual(rep["verdict"], "the lesion accounts for half or less")
        self.assertAlmostEqual(rep["described"]["price_list"]["burden"], 0.03)
        self.assertEqual(L.verdict([0.9, 0.85, 0.8, 0.95]), "the lesion accounts for the gap")
        self.assertEqual(L.verdict([0.9, 0.4, 0.8, 0.95]), "partly")


if __name__ == "__main__":
    unittest.main()
