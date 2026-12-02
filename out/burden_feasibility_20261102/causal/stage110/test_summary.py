"""Tests for stage 110's summary.py on stand-in detect, readout and report files (no runs needed).

/home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage110 -p 'test_*.py'
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summary as S  # noqa: E402

REFERENCE_HOLDS = {6, 10, 11, 12, 13}


def stand_in(folder, plain_holds, kernel=True, reports=True):
    rows, readout = {}, {}
    for s in S.SEEDS:
        for arm, holds in (("plain8", s in plain_holds), ("c8", s in REFERENCE_HOLDS)):
            run = f"{arm}_run_s{s}"
            value = 0.55 if holds else 0.05
            rows[f"{arm}_s{s}"] = {"run": run, "holds": holds, "last": [value, value], "worst": [value, value]}
            readout[f"{arm}_s{s}"] = {v: {"kernel": [value + 0.1, value + 0.1]} for v in ("T1", "FLAIR")}
            if reports:
                (folder / "runs" / run).mkdir(parents=True)
                history = [{"loss": {"global": 1.5}, "test": {"cross_view_code_r": 0.95}}]
                (folder / "runs" / run / "report.json").write_text(json.dumps({"history": history}))
    (folder / "detect.json").write_text(json.dumps({"rows": rows}))
    if kernel:
        (folder / "a.json").write_text(json.dumps(readout))


class RuleP(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual([S.rule_p(n) for n in (0, 2)], ["the recipe is stronger"] * 2)
        self.assertEqual([S.rule_p(n) for n in (3, 4)], ["unresolved"] * 2)
        self.assertEqual([S.rule_p(n) for n in (5, 10)], ["the additions do not help at matched width"] * 2)


class Read(unittest.TestCase):
    def test_counts_flips_and_readout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stand_in(tmp, plain_holds={6, 7})
            held, text = S.read(tmp, runs=tmp / "runs")
            self.assertEqual(held, {"plain8": 2, "c8": 5})
            self.assertIn("rule P: the recipe is stronger", text)
            self.assertIn("seeds where the arms differ: s7, s10, s11, s12, s13", text)
            self.assertIn("plain InfoNCE 2 of 10, the recipe 5 of 10", text)
            self.assertIn("loss 1.500 r 0.950", text)

    def test_without_readout_or_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stand_in(tmp, plain_holds=set(range(6, 11)), kernel=False, reports=False)
            held, text = S.read(tmp, runs=tmp / "runs")
            self.assertEqual(held["plain8"], 5)
            self.assertIn("rule P: the additions do not help at matched width", text)
            self.assertNotIn("read non-linearly", text)
            self.assertNotIn("loss", text.split("rule P")[0])


if __name__ == "__main__":
    unittest.main()
