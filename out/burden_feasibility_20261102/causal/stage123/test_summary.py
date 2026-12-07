"""Tests for stage 123's summary.py on stand-in score files (no runs needed).

/home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage123 -p 'test_summary.py'
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summary as S  # noqa: E402


def stand_in(folder, complete, style, bias):
    """complete/style/bias: {arm label: value or per-seed function}."""
    detect, kernel, styles, rbf, decoder = {}, {}, {}, {"tabular": {"bias": 0.6}}, {}
    for ae, ref, width, seeds, ae_prefix, ref_prefix in S.ARMS:
        for lab, prefix in ((ae, ae_prefix), (ref, ref_prefix)):
            for s in seeds:
                ok = complete[lab](s)
                detect[f"{lab}_s{s}"] = {"holds": ok}
                kernel[f"{lab}_s{s}"] = {"holds_kernel": ok, "T1": {"kernel": [0.5 if ok else 0.1, 0.5]},
                                         "FLAIR": {"kernel": [0.5 if ok else 0.1, 0.5]}}
                own = [style[lab], 0.0, 0.0]
                styles[f"{prefix}_s{s}"] = {"read": {v: {"code": {"own": own, "other": [0.0, 0.0, 0.0]}}
                                                     for v in ("t1", "flair")}}
                for v in S.VIEWS:
                    rbf[f"{lab}_s{s} / {v}"] = {"bias": bias[lab]}
                    decoder[f"{lab}_s{s} / {v}"] = {"image_tabular_f1": 0.9}
    for name, value in (("detect.json", {"rows": detect}), ("a.json", kernel), ("style.json", styles),
                        ("tabular_rbf.json", {"summary": rbf}), ("tabular_rbfdecoder.json", {"summary": decoder})):
        (folder / name).write_text(json.dumps(value))


class Rules(unittest.TestCase):
    def test_contrastive_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stand_in(tmp,
                     complete={"ae8": lambda s: s < 7, "c8": lambda s: s in (6, 10, 11, 12, 13, 15),
                               "ae10": lambda s: s < 68, "p10": lambda s: True},
                     style={"ae8": 0.6, "c8": 0.02, "ae10": 0.5, "p10": 0.01},
                     bias={"ae8": 0.14, "c8": 0.09, "ae10": 0.11, "p10": 0.08})
            result, text = S.read(tmp)
            self.assertEqual(result["gaps"], [5, 8])
            self.assertEqual(result["I"], "the contrastive code identifies the causes more often")
            self.assertEqual(result["S"], "reconstruction keeps each view's style")
            self.assertEqual(result["E"], "the contrastive code is the better adjustment set")
            self.assertIn("8 units: reconstruction 1, contrastive 6", text)

    def test_no_difference_and_unresolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stand_in(tmp, complete={"ae8": lambda s: s < 11, "c8": lambda s: s < 12, "ae10": lambda s: True,
                                    "p10": lambda s: True},
                     style={"ae8": 0.05, "c8": 0.02, "ae10": 0.2, "p10": 0.01},
                     bias={"ae8": 0.095, "c8": 0.09, "ae10": 0.08, "p10": 0.08})
            result, _ = S.read(tmp)
            self.assertEqual(result["I"], "no difference")
            self.assertEqual(result["S"], "unresolved")
            self.assertEqual(result["E"], "no difference")

    def test_thresholds(self):
        self.assertEqual(S.rule_i([3, 2]), "unresolved")
        self.assertEqual(S.rule_s([0.10, 0.05]), "it drops style too")
        self.assertEqual(S.rule_e([0.02, 0.03, 0.02, 0.05]), "the contrastive code is the better adjustment set")
        self.assertEqual(S.rule_e([0.02, -0.01, 0.02, 0.05]), "unresolved")


if __name__ == "__main__":
    unittest.main()
