"""Stage 302's added arm Wr: its reading, its commands, its gate C and the comparison of the two joins.

    python -m unittest out/burden_feasibility_20261102/causal/stage302/test_wr302.py     (from the repository root)
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wr302 as X  # noqa: E402

R = X.R


class Reading(unittest.TestCase):
    def test_the_three_words(self):
        self.assertEqual([X.reading(k, True) for k in (0, 1, 2)], [X.STANDS] * 3)
        self.assertEqual([X.reading(k, True) for k in (3, 5, 7)], [X.UNDECIDED] * 3)
        self.assertEqual([X.reading(k, True) for k in (8, 9, 10)], [X.BATCHES] * 3)

    def test_an_arm_that_did_not_train_decides_nothing(self):
        for held in (0, 5, 10):
            self.assertTrue(X.reading(held, False).startswith(X.UNDECIDED))
            self.assertNotIn(X.STANDS, X.reading(held, False))

    def test_the_comparison_at_two_misses_r2_s_bar(self):
        p = [R.S6.fisher(7, k) for k in range(3)]
        self.assertTrue(p[0] < p[1] < R.ALPHA < p[2])


class Commands(unittest.TestCase):
    def test_wr_is_w_with_random_batches(self):
        def commands(script, steps):
            text = subprocess.run(["bash", str(HERE / script), "a", *steps], cwd=HERE.parents[3], capture_output=True, text=True,
                                  env={**os.environ, "DRY": "1"}).stdout
            return [line for line in text.splitlines() if " cold 20000 2000 " in line]

        mine, whole = commands("wr302.sh", ["train"]), commands("test302.sh", ["train"])[:10]
        self.assertEqual(len(mine), 10)
        back = [c.replace("--code-neighbours 1999", "--code-neighbours 31").replace("s302a_nb1999_codebatch", "s302a_codebatch") for c in mine]
        self.assertEqual(back, whole)
        self.assertEqual([c.split()[3].rsplit("/", 1)[1] for c in mine], [R.run_name("a", X.ARM, s) for s in X.SEEDS])

    def test_the_test_s_own_arms_are_unchanged(self):
        self.assertEqual({k: v for k, v in R.arms("a").items() if k != X.ARM}, X._test_arms("a"))


class GateC(unittest.TestCase):
    def test_neighbour_batches_or_the_cube_fail(self):
        reference = json.loads((R.D / "runs" / R.S6.REFERENCE / "report.json").read_text())["args"]
        bank = "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_s302a"
        cases = {"good": {}, "neighbours": {"code_neighbours": "31"}, "cube": {"bank": bank + "_cube"}, "width": {"content_units": "8"}}
        with tempfile.TemporaryDirectory() as tmp:
            old = R.D, R.ROOT
            try:
                fake = Path(tmp) / "out" / "burden_feasibility_20261102"
                (fake / "causal" / "stage267").mkdir(parents=True)
                (fake / "causal" / "stage267" / "warm.py").write_bytes((old[0] / "causal" / "stage267" / "warm.py").read_bytes())
                for name, change in {**cases, R.S6.REFERENCE: None}.items():
                    args = reference if change is None else {**reference, "content_units": "11", "code_neighbours": "1999", "seed": "6",
                                                             "keep_checkpoints": "True", "out": name, "bank": bank, **change}
                    (fake / "runs" / name).mkdir(parents=True)
                    (fake / "runs" / name / "report.json").write_text(json.dumps({"args": args}))
                R.D, R.ROOT = fake, Path(tmp)
                got = {name: R.gate_c("a", [(X.ARM, name)])["passes"] for name in cases}
            finally:
                R.D, R.ROOT = old
        self.assertEqual(got, {"good": True, "neighbours": False, "cube": False, "width": False})


class Joins(unittest.TestCase):
    def test_the_gap_is_wr_s_bias_minus_rr_s(self):
        def cell(joined, alone=0.09):
            return {("on", kind, view): {(s, t): v for s in X.SEEDS for t in range(4)} for view in ("T1", "FLAIR")
                    for kind, v in (("alone", alone), ("joined", joined))}

        out = X.joins_compared(cell(0.09), cell(0.05), 4)
        for view in ("T1", "FLAIR"):
            self.assertAlmostEqual(out[view]["gap"][0], 0.04)
            self.assertEqual(out[view]["alone_differs_by"], 0.0)
        self.assertGreater(X.joins_compared(cell(0.09, alone=0.10), cell(0.05), 4)["T1"]["alone_differs_by"], 1e-3)


if __name__ == "__main__":
    unittest.main()
