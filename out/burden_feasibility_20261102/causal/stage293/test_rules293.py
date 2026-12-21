"""Stage 293's rule words. From out/burden_feasibility_20261102, with
PYTHONPATH=.:../regional_pilot_20261028/shim:../..:  python causal/stage293/test_rules293.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rules293 as R  # noqa: E402


def st(burden):
    s = ["out"] * len(R.NAMES)
    s[R.BURDEN] = burden
    return s


class Rules293(unittest.TestCase):
    def test_rule_b_cuts(self):
        self.assertTrue(R.rule_b({s: st("in") for s in R.SEEDS})[1].startswith("E's network reads"))
        four = {s: st("in") for s in R.SEEDS}
        four[170] = st("border")
        self.assertEqual(R.rule_b(four), (4, "E's network reads burden's own part in the parcel"))
        self.assertEqual(R.rule_b({**four, 169: st("out")}), (3, "unresolved"))
        one = {166: st("in"), 167: st("out"), 168: st("border"), 169: st("out"), 170: st("out")}
        self.assertEqual(R.rule_b(one), (1, "it does not either"))

    def test_rule_b_failed_l_counts_not_in(self):
        statuses = {s: st("in") for s in R.SEEDS}
        statuses[166] = statuses[167] = None
        self.assertEqual(R.rule_b(statuses), (3, "unresolved"))

    def test_rule_n_words_and_rank(self):
        c = [0.10, -0.02, 0.41, 0.14, 0.02]  # stage 275's g10
        self.assertEqual(R.rule_n([0.45, 0.50, 0.52, 0.48, 0.55], c)[1], "E's network reads more")
        self.assertEqual(R.rule_n([0.40, 0.50, 0.52, 0.48, 0.55], c)[1], "unresolved")  # 0.40 is below C's 0.41
        self.assertEqual(R.rule_n([0.11, 0.0, 0.40, 0.15, 0.03], c)[1], "level")
        self.assertEqual(R.rule_n([-0.1, -0.2, -0.15, -0.12, -0.3], [0.0, 0.1, 0.2, 0.05, 0.3])[1],
                         "C's network reads more")

    def test_answer(self):
        self.assertEqual(R.answer("E's network reads burden's own part in the parcel", "E's network reads more"),
                         "the network is why")
        self.assertEqual(R.answer("it does not either", "level"), "the network is not why")
        self.assertTrue(R.answer("unresolved", None).startswith("as they stand"))

    def test_partner_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            reads = {str(s): {"g10": {"T1": [0, 0, 0.2 + s / 1000, 0, 0, 0, 0], "FLAIR": [0, 0, 0.5, 0, 0, 0, 0]}}
                     for s in R.SEEDS}
            path = Path(tmp) / "code_reads.json"
            path.write_text(json.dumps({"names": R.NAMES, "tag": "", "reads": reads}))
            got = R.partner_reads(path, "g10")
            self.assertAlmostEqual(got[166], 0.366)
            self.assertEqual(len(got), 5)
            del reads["170"]
            path.write_text(json.dumps({"names": R.NAMES, "tag": "", "reads": reads}))
            self.assertIsNone(R.partner_reads(path, "g10"))
            self.assertIsNone(R.partner_reads(Path(tmp) / "absent.json", "g10"))

    def test_stage_275_g10_partner(self):
        got = R.partner_reads(R.PARTNER["g10"], "g10")
        self.assertEqual([round(v, 2) for v in got.values()], [0.10, -0.02, 0.41, 0.14, 0.02])

    def test_gate_m_on_the_written_banks(self):
        self.assertEqual([x for parcel in ("g09", "g10") for x in R.mask293.check(parcel)], [])


if __name__ == "__main__":
    unittest.main()
