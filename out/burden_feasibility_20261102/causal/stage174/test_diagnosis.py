"""Tests for stage 174's diagnosis.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage174/test_diagnosis.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnosis as DX  # noqa: E402


class Labels(unittest.TestCase):
    def test_tasks_and_conversion(self):
        values = {"A": {"diagnosis": 0.0}, "B": {"diagnosis": 1.0}, "C": {"diagnosis": 2.0}, "D": {"diagnosis": 1.0},
                  "E": {"diagnosis": 1.0}, "F": {"diagnosis": 1.0}}
        prognosis = {"B": {"mci": 1.0, "time": 2.0, "event": 1.0},  # converts within 3 years
                     "D": {"mci": 1.0, "time": 4.0, "event": 0.0},  # stable, followed 4 years
                     "E": {"mci": 1.0, "time": 1.5, "event": 0.0},  # followed too briefly: left out
                     "F": {"mci": 1.0, "time": 3.5, "event": 1.0},  # converts after 3 years: stable within 3
                     "A": {"mci": 0.0, "time": 5.0, "event": 0.0}}
        lab = DX.task_labels(values, prognosis, list("ABCDEF"))
        self.assertEqual(lab["cn_ad"], {"A": 0, "C": 1})
        self.assertEqual(lab["cn_mci"], {"A": 0, "B": 1, "D": 1, "E": 1, "F": 1})
        self.assertEqual(lab["mci_ad"], {"B": 0, "C": 1, "D": 0, "E": 0, "F": 0})
        self.assertEqual(lab["conversion"], {"B": 1, "D": 0, "F": 0})


class Classifier(unittest.TestCase):
    def test_auc_matches_sklearn(self):
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 300)
        s = y + rng.normal(size=300)
        s[:20] = 0.5  # ties
        self.assertAlmostEqual(DX.auc(y, s), roc_auc_score(y, s), places=12)

    def test_a_separating_code_beats_noise(self):
        rng = np.random.default_rng(1)
        n = 400
        ids = [f"S{i:04d}" for i in range(n)]
        dx = rng.integers(0, 3, n).astype(float)
        values = {s: {"diagnosis": dx[i]} for i, s in enumerate(ids)}
        labels = DX.task_labels(values, {}, ids)
        at = {s: i for i, s in enumerate(ids)}
        good = np.column_stack([dx + 0.7 * rng.normal(size=n), rng.normal(size=(n, 5))])
        noise = rng.normal(size=(n, 6))
        feats = {"c_s1": (at, good), "c_s2": (at, good + 0.1 * rng.normal(size=good.shape)),
                 "a_s1": (at, noise), "a_s2": (at, rng.normal(size=(n, 6)))}
        out, boots = DX.classify(feats, labels, ids)
        self.assertFalse(out["conversion"]["read"])  # no conversion labels
        self.assertGreater(out["cn_ad"]["auc"]["c_s1"], 0.9)
        self.assertLess(abs(out["cn_ad"]["auc"]["a_s1"] - 0.5), 0.1)
        x = DX.deltas(out, boots, {"2mm": (["c_s1", "c_s2"], ["a_s1", "a_s2"])})
        self.assertEqual(DX.verdict(x["cn_ad"]["2mm"]["delta"]), "contrastive classifies better")
        self.assertEqual(DX.verdict_x(x), "the contrastive code classifies better")


class Rules(unittest.TestCase):
    def test_verdicts_and_end_to_end(self):
        cell = lambda d, lo, hi: {"contrastive": 0.8 + d, "autoencoder": 0.8,  # noqa: E731
                                  "delta": {"point": d, "lo": lo, "hi": hi}}
        self.assertEqual(DX.verdict(cell(0.005, -0.01, 0.02)["delta"]), "level")
        self.assertEqual(DX.verdict(cell(-0.04, -0.07, -0.01)["delta"]), "autoencoder classifies better")
        self.assertEqual(DX.verdict_x({"cn_ad": {"2mm": cell(0.04, 0.01, 0.07), "3mm": cell(-0.04, -0.07, -0.01)}}),
                         "mixed or unresolved")
        rep = {"one_mm_seeds": [1, 2], "counts": {t: {"n": 100, "positives": 50} for t in DX.TASKS},
               "tasks": {t: {"n": 100, "positives": 50, "read": t != "conversion",
                             "auc": {"freesurfer_anchors": 0.85, "age_sex": 0.7}} for t in DX.TASKS},
               "X": {t: {"2mm": cell(0.005, -0.01, 0.02)} for t in DX.TASKS[:3]}, "X_views": {}}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "score.json"
            p.write_text(json.dumps(rep))
            v = DX.rules(p, Path(tmp) / "rules.txt")
            self.assertEqual(v["X"], "level")
            self.assertIn("provisional", (Path(tmp) / "rules.txt").read_text())


if __name__ == "__main__":
    unittest.main()
