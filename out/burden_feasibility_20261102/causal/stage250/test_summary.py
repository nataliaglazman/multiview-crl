"""Tests for stage 250's summary.py on stand-in readouts, reports and exports (no runs needed)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summary as S  # noqa: E402


def stand_in(folder, complete, holds, reference_complete=S.COMPLETE, reference_holds=S.HOLDS, skip=()):
    kernel, linear = {}, {}
    (folder / "pool").mkdir()
    rng = np.random.default_rng(0)
    for s in S.SEEDS:
        for arm, whole, linear_set in (("n20k", complete, holds), ("n2k", reference_complete, reference_holds)):
            label, run = f"{arm}_s{s}", f"{arm}_run_s{s}"
            if label in skip:
                continue
            k, l = (0.6 if s in whole else 0.1), (0.5 if s in linear_set else 0.0)
            kernel[label] = {v: {"kernel": [k, k], "linear": [l, l]} for v in S.VIEWS}
            kernel[label] |= {"holds_kernel": s in whole, "holds_linear": s in linear_set}
            linear[label] = {"run": run, "holds": s in linear_set, "last": [l, l], "worst": [l, l], "rho1": 0.4}
            (folder / "runs" / run).mkdir(parents=True)
            spread = {"anatomy": 0.4 if arm == "n20k" else 0.5}
            history = [{"loss": {"global": 0.3}, "test": {"cross_view_code_r": 0.98}, "spread": spread}]
            (folder / "runs" / run / "report.json").write_text(json.dumps({"history": history}))
            code = rng.normal(size=(1000, 8))
            noisy = code + (0.0 if arm == "n2k" else 2.0) * rng.normal(size=code.shape)
            other = code + 2.0 * rng.normal(size=code.shape)
            np.savez(folder / "pool" / f"{run}.npz", code_train=np.stack([code, noisy]), code_test=np.stack([code, other]))
    (folder / "a.json").write_text(json.dumps(kernel))
    (folder / "detect.json").write_text(json.dumps({"rows": linear}))


def read(complete, holds, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stand_in(tmp, complete, holds, **kwargs)
        return S.read(tmp, runs=tmp / "runs", pool=tmp / "pool")


class RuleR(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual([S.rule_r(n) for n in (0, 6, 7)], ["stands"] * 3)
        self.assertEqual(S.rule_r(8), "unresolved")
        self.assertEqual([S.rule_r(n) for n in (9, 10)], ["changes"] * 2)


class Read(unittest.TestCase):
    def test_stands(self):
        result, text = read({6, 7, 10, 11, 12, 13}, {6, 10, 11})
        self.assertEqual((result["complete"], result["holds"], result["verdict"]), (6, 3, "stands"))
        self.assertIn("draft A", text)
        self.assertIn("paired, complete: gained [s7], lost [s15]", text)
        self.assertIn("neighbourhood spread, anatomy: 0.400 on 20,000, 0.500 on 2,000", text)

    def test_changes_and_the_readings_disagree(self):
        result, text = read(set(range(6, 15)), {6, 10, 11, 12, 13})
        self.assertEqual((result["verdict"], result["linear_verdict"]), ("changes", "stands"))
        self.assertIn("draft B", text)
        self.assertIn("the non-linear one decides", text)

    def test_unresolved(self):
        result, text = read(set(range(6, 14)), set(range(6, 14)))
        self.assertEqual(result["verdict"], "unresolved")
        self.assertIn("draft C", text)
        self.assertNotIn("disagree", text)

    def test_linear_above_non_linear_is_flagged(self):
        _, text = read(set(range(6, 13)), set(range(6, 15)))
        self.assertIn("check the readouts before any wording", text)

    def test_the_top1_gap(self):
        result, _ = read({6}, {6})
        self.assertLess(abs(result["gaps"]["n20k"]), 0.02)  # training subjects found no more often than test ones
        self.assertGreater(result["gaps"]["n2k"], 0.5)  # the stand-in reference has learned its training pairs

    def test_not_read_when_the_reference_moves_or_a_seed_is_missing(self):
        result, text = read({6}, {6}, reference_complete={6})
        self.assertIsNone(result)
        self.assertIn("the reference reads differently", text)
        self.assertNotIn("RULE R", text)
        result, text = read({6}, {6}, skip=("n20k_s9",))
        self.assertIsNone(result)
        self.assertIn("missing n20k_s9", text)


if __name__ == "__main__":
    unittest.main()
