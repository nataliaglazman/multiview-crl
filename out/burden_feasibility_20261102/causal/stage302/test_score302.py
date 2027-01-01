"""Stage 302: the pilot's rule and its read-out text.

    python -m unittest out/burden_feasibility_20261102/causal/stage302/test_score302.py     (from the repository root)
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score302 as R  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "spot", "thickness", "temporal", "lr", "sulcal"]


def row(spot_t1, spot_flair, others=0.9, complete=False):
    r2 = [others] * 8
    t1, flair = list(r2), list(r2)
    t1[3], flair[3] = spot_t1, spot_flair
    return {"names": NAMES, "T1": {"r2": t1}, "FLAIR": {"r2": flair}, "complete": complete}


class PilotRule(unittest.TestCase):
    def test_at_most_one_of_five_uses_the_rung(self):
        self.assertEqual([R.pilot_rule(k, 5) for k in range(6)], [R.USE, R.USE] + [R.STRONG] * 4)

    def test_fewer_than_five_codes_is_not_read(self):
        for n in (0, 3, 4):
            self.assertTrue(R.pilot_rule(0, n).startswith("not read"))

    def test_held_needs_both_views(self):
        rows = [row(0.41, 0.39), row(0.40, 0.40), row(0.9, 0.1), row(-0.1, -0.1), row(0.7, 0.8)]
        self.assertEqual(R.S6.held_count(rows, NAMES, "spot"), 2)
        self.assertEqual(R.S6.held_count(rows, NAMES, "brain"), 5)

    def test_names(self):
        self.assertEqual(R.run_name("a", 16), "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_codebatch_predict0_c11_20k_s16")
        self.assertEqual(R.PILOT_SEEDS, (16, 17, 18, 19, 20))
        self.assertFalse(set(R.PILOT_SEEDS) & set(R.S6.SEEDS))  # pilot seeds are not the test's


class GateC(unittest.TestCase):
    def test_a_run_with_another_width_or_bank_fails(self):
        reference = json.loads((R.D / "runs" / R.S6.REFERENCE / "report.json").read_text())["args"]
        with tempfile.TemporaryDirectory() as tmp:
            old = R.D
            try:
                fake = Path(tmp) / "out" / "burden_feasibility_20261102"
                (fake / "causal" / "stage267").mkdir(parents=True)
                (fake / "causal" / "stage267" / "warm.py").write_bytes((old / "causal" / "stage267" / "warm.py").read_bytes())
                for name, change in (("good", {}), ("wide", {"content_units": "12"}), ("other", {"jitter": "9"})):
                    args = {**reference, "content_units": "11", "seed": "16", "keep_checkpoints": "True", "out": name,
                            "bank": "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_s302a", **change}
                    (fake / "runs" / name).mkdir(parents=True)
                    (fake / "runs" / name / "report.json").write_text(json.dumps({"args": args}))
                (fake / "runs" / R.S6.REFERENCE).mkdir(parents=True)
                (fake / "runs" / R.S6.REFERENCE / "report.json").write_text(json.dumps({"args": reference}))
                R.D, R.ROOT = fake, Path(tmp)
                self.assertTrue(R.gate_c("a", ["good"])["passes"])
                self.assertFalse(R.gate_c("a", ["good", "wide"])["passes"])
                self.assertFalse(R.gate_c("a", ["other"])["passes"])
                self.assertFalse(R.gate_c("b", ["good"])["passes"])  # another rung's bank
            finally:
                R.D, R.ROOT = old, old.parents[1]


class Text(unittest.TestCase):
    def test_the_read_names_the_rule_and_the_next_step(self):
        rows = [row(0.1, 0.2), row(0.5, 0.6), row(-0.1, 0.0), row(0.0, 0.1), row(0.2, 0.3)]
        report = {"letter": "a", "codes": 5, "held": 1, "complete": 0,
                  "spot_reads": {f"s{16 + i}": [r["T1"]["r2"][3], r["FLAIR"]["r2"][3]] for i, r in enumerate(rows)},
                  "described": R.S6.describe(rows, NAMES), "floor": None, "loss": [(4.0, 1.0)] * 5,
                  "rule": R.pilot_rule(1, 5), "next": "the test (arms W, Rn, Rr) on this rung"}
        text = R.show(report, NAMES, {"T": {"passes": True, "note": "5 of 5"}})
        self.assertIn("held (at 0.4 or more in both views) in 1 of 5 codes", text)
        self.assertIn("THE PILOT'S RULE: the rung is the test bank", text)
        self.assertIn("s17 +0.50 / +0.60", text)


if __name__ == "__main__":
    unittest.main()
