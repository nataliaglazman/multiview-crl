"""Tests for stage 111's summary.py on stand-in detect, readout and report files (no runs needed).

/home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage111 -p 'test_summary.py'
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summary as S  # noqa: E402

RECIPE_HOLDS = {6, 10, 11, 12, 13}


def stand_in(folder, holds, kernel=True, reports=True):
    """``holds``: arm -> the seeds that hold."""
    rows, readout = {}, {}
    for arm, seeds in holds.items():
        for s in S.SEEDS:
            run = f"{arm}_run_s{s}"
            value = 0.55 if s in seeds else 0.05
            rows[f"{arm}_s{s}"] = {"run": run, "holds": s in seeds, "last": [value, value], "worst": [value, value]}
            readout[f"{arm}_s{s}"] = {v: {"kernel": [value + 0.1, value + 0.1]} for v in ("T1", "FLAIR")}
            if reports:
                (folder / "runs" / run).mkdir(parents=True)
                loss = {"global": 1.5, "cosine": 1.7} if arm.endswith("euc8") else {"global": 1.6}
                history = [{"loss": loss, "test": {"cross_view_code_r": 0.95}}]
                (folder / "runs" / run / "report.json").write_text(json.dumps({"history": history}))
    (folder / "detect.json").write_text(json.dumps({"rows": rows}))
    if kernel:
        (folder / "a.json").write_text(json.dumps({k: v for k, v in readout.items() if k.split("_")[0].endswith("euc8")}))


class RuleL(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual([S.rule_l(n) for n in (0, 5)], ["the loss does not help"] * 2)
        self.assertEqual([S.rule_l(n) for n in (6, 7)], ["unresolved"] * 2)
        self.assertEqual([S.rule_l(n) for n in (8, 10)], ["the loss repairs the matched-width code"] * 2)


class Read(unittest.TestCase):
    def test_counts_changes_and_readout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            holds = {"euc8": {6, 7, 8, 9, 10, 11, 12, 14}, "c8": RECIPE_HOLDS, "peuc8": {6, 7}, "plain8": {7}}
            stand_in(tmp, holds)
            held, text = S.read(tmp, runs=tmp / "runs")
            self.assertEqual(held, {"euc8": 8, "c8": 5, "peuc8": 2, "plain8": 1})
            self.assertIn("rule L, euc8: the loss repairs the matched-width code", text)
            self.assertIn("rule L, peuc8: the loss does not help", text)
            self.assertIn("holds where the reference fails: s7, s8, s9, s14; fails where the reference holds: s13", text)
            self.assertIn("holds where the reference fails: s6; fails where the reference holds: none", text)
            self.assertIn("kernel last >= 0.40 in both views): 8 of 10", text)
            self.assertIn("loss 1.500 cosine 1.700 r 0.950", text)

    def test_without_readout_or_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stand_in(tmp, {"euc8": {6, 7, 8, 9, 10, 11}, "c8": RECIPE_HOLDS, "peuc8": set(), "plain8": set()},
                     kernel=False, reports=False)
            held, text = S.read(tmp, runs=tmp / "runs")
            self.assertEqual(held["euc8"], 6)
            self.assertIn("rule L, euc8: unresolved", text)
            self.assertNotIn("read non-linearly", text)
            self.assertNotIn("cosine 1.", text)


if __name__ == "__main__":
    unittest.main()
