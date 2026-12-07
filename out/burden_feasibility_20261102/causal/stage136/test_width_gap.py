"""Tests for stage 136's width_gap.py: the rules on stand-in score files, and the reference bundles' rows.

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest \
        out/burden_feasibility_20261102/causal/stage136/test_width_gap.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import width_gap as W  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
SEEDS = range(76, 81)


def stand_in(tmp, ae_bias, weak):
    """Score files as score_s136.sh and `measure` write them, with every AE16 code at ae_bias and `weak` own-part
    directions below .40, and every C16 code at bias .08 with none."""
    tmp = Path(tmp)
    summary, effects, codes, kernel = {}, {}, {}, {}
    for s in SEEDS:
        for lab, bias, n_weak in (("ae16", ae_bias, weak), ("c16", 0.08, 0)):
            codes[f"{lab}_s{s}"] = {v: {"own_r2": [0.9] * 7, "spectrum": [0.9] * (7 - n_weak) + [0.1] * n_weak,
                                        "pair": 0.5} for v in W.VIEWS}
            kernel[f"{lab}_s{s}"] = {"holds_kernel": n_weak == 0}
            for v in W.VIEWS:
                summary[f"{lab}_s{s} / {v}"] = {"bias": bias, "image_tabular_f1": 0.9}
                for w in W.L.SETS:
                    effects[f"{lab}_s{s} / {v} | {w}"] = {"bias": bias - (0.04 if w == "+burden" and lab == "ae16"
                                                                          else 0.0)}
    (tmp / "tabular_rbf.json").write_text(json.dumps({"summary": summary}))
    (tmp / "tabular_rbfdecoder.json").write_text(json.dumps({"summary": summary}))
    (tmp / "readout.json").write_text(json.dumps({"codes": codes, "replica": {"passes": True, "largest_gap": 0.0}}))
    (tmp / "effects.json").write_text(json.dumps({"names": NAMES, "summary": effects, "replica": {"passes": True}}))
    (tmp / "a.json").write_text(json.dumps(kernel))
    return tmp


class Rules(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(W.rule_w([0.01, 0.02]), "width closes the gap")
        self.assertEqual(W.rule_w([0.09, 0.08]), "width does not close it")
        self.assertEqual(W.rule_w([0.09, 0.05]), "partly")
        self.assertEqual(W.rule_k(1), "the autoencoder holds the content at 16 units")
        self.assertEqual(W.rule_k(3), "it still loses three")
        self.assertEqual(W.rule_k(2.5), "partly")
        self.assertEqual(W.reading("width does not close it", "it still loses three"), "the objective, not the width")
        self.assertEqual(W.reading("width closes the gap", "it still loses three"), "mixed")

    def test_rules_on_stand_ins(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep = W.rules(stand_in(tmp, 0.20, 3))
            self.assertEqual(rep["W"]["verdict"], "width does not close it")
            np.testing.assert_allclose(rep["W"]["gaps"], [0.12, 0.12])
            self.assertEqual(rep["K"]["median"], 3)
            self.assertEqual(rep["reading"], "the objective, not the width")
            self.assertAlmostEqual(rep["decomposition"]["T1"]["B"], 0.04 / 0.12)
        with tempfile.TemporaryDirectory() as tmp:
            rep = W.rules(stand_in(tmp, 0.09, 0))
            self.assertEqual(rep["reading"], W.reading("width closes the gap",
                                                       "the autoencoder holds the content at 16 units"))


class References(unittest.TestCase):
    def test_c16_bundles_share_stage_123s_rows(self):
        base = np.load(W.L.bundles()["c8_s6"], allow_pickle=True)
        for label, path in W.bundles().items():
            if not label.startswith("c16"):
                continue
            d = np.load(path, allow_pickle=True)
            self.assertIn("z_own", d.files)
            np.testing.assert_array_equal(d["z_content"], base["z_content"])
            np.testing.assert_array_equal(d["z_own"], base["z_own"])
            self.assertEqual(d["emb_view1"].shape, (1000, 16))


if __name__ == "__main__":
    unittest.main()
