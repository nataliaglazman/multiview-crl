"""Tests for stage 285's counting and words (rules: causal/stage285/NOTES.md)."""
import json
import unittest

import score285 as S


class R285(unittest.TestCase):
    def test_g09_step_a_entries(self):
        self.assertEqual(S.step_a_g09(), S.G09_IN)

    def test_stage_275_g09_misses_three_in_every_seed(self):
        r = json.loads((S.S275 / "run" / "code_reads.json").read_text())["reads"]
        self.assertEqual([len(S.g09_missing(r[str(s)])) for s in S.SEEDS], [3] * 5)
        self.assertEqual(S.verdict_g([3] * 5), "it does not")

    def test_stage_171_g09_misses_nothing(self):
        r = json.loads((S.S5.S271 / "known" / "code_reads.json").read_text())["reads"]
        self.assertEqual([len(S.g09_missing(r[str(s)])) for s in S.SEEDS], [0] * 5)

    def test_words(self):
        self.assertEqual(S.verdict_g([0, 1, 1, 0, 4]), "g09's block trains with random batches")
        self.assertEqual(S.verdict_g([1, 1, 2, 3, 3]), "unresolved")
        self.assertEqual(S.verdict_g([3, 3, 4, 4, 0]), "it does not")

    def test_cross_view_record_parses_stage_275(self):
        r = S.record_cross_view(S.HERE.parent.parent / "logs" / f"{S.PREFIX['275']}_s166.log")
        self.assertEqual(len(r), 16)
        self.assertAlmostEqual(r[9], 0.63, places=2)


    def test_without_g09_on_stage_275_equals_the_full_shares(self):
        import score271 as S2

        d = S.S275 / "run" / "heads"
        for s in S.SEEDS:
            got = S2.recovered_pairs(d, f"C{s}", "H")
            self.assertEqual(S.without_g09(d, f"C{s}", *got), S2.shares(*got))  # g09's pairs were not readable there


if __name__ == "__main__":
    unittest.main()
