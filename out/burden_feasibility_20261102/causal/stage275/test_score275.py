"""Tests for stage 275's R275a counting and words (rules: causal/stage275/NOTES.md)."""
import json
import unittest
from pathlib import Path

import score275 as S


class R275a(unittest.TestCase):
    def test_stage_171_reads_give_its_known_ten_extra(self):
        old = json.loads((S.S271 / "known" / "code_reads.json").read_text())["reads"]
        scan = S.step_a_status()
        for s in S.SEEDS:
            st = {c: S.K.status_from_reads(old[str(s)][c]) for c in S.K.PARCELS}
            ex, mi = S.extra_missing(st, scan)
            self.assertEqual(len(ex), 10)
            self.assertEqual(sum(f == "temporal" for _, f in ex), 8)
            self.assertLessEqual(len(mi), 1)

    def test_step_a_against_itself_has_nothing_extra_or_missing(self):
        scan = S.step_a_status()
        self.assertEqual(S.extra_missing(scan, scan), ([], []))

    def test_words(self):
        self.assertEqual(S.verdict_a([0, 1, 2, 2, 9]), "the blocks hold only what their scans show")
        self.assertEqual(S.verdict_a([6, 7, 9, 10, 0]), "they still hold more than their scans show")
        self.assertEqual(S.verdict_a([2, 2, 3, 6, 6]), "unresolved")


if __name__ == "__main__":
    unittest.main()
