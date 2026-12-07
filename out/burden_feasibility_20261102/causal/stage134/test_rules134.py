"""Tests for stage 134: the pinned adni_anchors.score on stage 122's toy subjects with an autoencoder-like code added,
then rules134 on its output (no ADNI data).

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage134/test_rules134.py
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[1] / "stage90", HERE.parents[0] / "stage122", HERE):
    sys.path.insert(0, str(p))  # the pinned adni_anchors.py (this folder's) comes first
import adni_anchors as A  # noqa: E402
import rules134 as R  # noqa: E402
import test_stage122 as T122  # noqa: E402


class EndToEnd(unittest.TestCase):
    def test_score_and_rules(self):
        self.assertTrue(A.__file__.startswith(str(HERE)))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            T122.toy(tmp)
            charts = tmp / "method_charts"
            charts.mkdir()
            shutil.copy(tmp / "charts" / "toy20_u10.npz", charts)
            codes = {"toy16": tmp / "toy16.npz", "toy20": tmp / "toy20.npz", "ae64": tmp / "ae64.npz"}
            floors = {"toy16": tmp / "toy16_floor.npz", "toy20": tmp / "toy20_floor.npz", "ae64": tmp / "ae64_floor.npz"}
            A.score(tmp / "score.json", tmp / "anchors.csv", codes, floors, [charts], None)
            score = json.loads((tmp / "score.json").read_text())
            self.assertIn("ae64", score["r2"]["same_visit"])
            self.assertIn("ae64@untrained", score["r2"]["same_visit"])
            self.assertIn("toy20_u10", score["r2"]["same_visit"])
            rep = R.rules(tmp / "score.json", tmp / "score.json", tmp / "rules.txt", ae="ae64", chart="toy20_u10")
            self.assertEqual(rep["replica"]["differ"], [])
            self.assertIn(rep["L"], ("keeps it as well", "loses it", "partly"))
            self.assertIn(rep["W"]["verdict"], ("loses them", "keeps them as well", "unresolved"))


if __name__ == "__main__":
    unittest.main()
