"""Tests for stage 166's scorer: the entries are step A's 57, the rules' cut-offs fall where HANDOFF puts them, drops use
the lower view, and the one-pass gather equals stage 165's."""

import json
import unittest

import numpy as np

import score as S


class EntryTests(unittest.TestCase):
    def test_entries(self):
        ents = S.entries(json.loads(S.STEP_A.read_text()))
        self.assertEqual(len(ents), 57)
        self.assertEqual([e for e in ents if e[1] in S.MUST], [("g09", "ventricle"), ("g09", "burden"), ("g10", "burden")])

    def test_export_names(self):
        self.assertEqual(S.export_path("x", 166, "trained").name, "geo16_s166_trained.npz")
        self.assertEqual(S.export_path("x", 166, "floor").name, "geo16_s166_untrained.npz")
        self.assertEqual(S.export_path("x", 166, "moved").name, "geo16_s166_shifttag2.npz")


class RuleTests(unittest.TestCase):
    def held(self, n_false, must_false=False):
        keys = [f"g{i:02d}|brain" for i in range(54)] + ["g09|ventricle", "g09|burden", "g10|burden"]
        h = {k: True for k in keys}
        for k in keys[:n_false]:
            h[k] = False
        if must_false:
            h["g10|burden"] = False
        return h

    def test_run_passes_at_90_percent_with_every_must_entry(self):
        self.assertTrue(S.run_passes(self.held(5)))  # 52 of 57
        self.assertFalse(S.run_passes(self.held(6)))  # 51 of 57
        self.assertFalse(S.run_passes(self.held(0, must_false=True)))

    def test_verdict_s166(self):
        self.assertIn("gives", S.verdict_s166(4, 5))
        self.assertIn("does not", S.verdict_s166(2, 5))
        self.assertEqual(S.verdict_s166(3, 5), "unresolved")
        self.assertIn("not read", S.verdict_s166(1, 1))

    def test_verdict_t166(self):
        self.assertIn("does not matter", S.verdict_t166(0.04, 0.0, 0.5, 0.5))
        self.assertIn("tolerate the", S.verdict_t166(0.20, 0.10, 0.5, 0.5))
        self.assertIn("do not", S.verdict_t166(0.20, 0.20, 0.5, 0.5))
        self.assertEqual(S.verdict_t166(0.20, 0.15, 0.5, 0.5), "unresolved")
        self.assertIn("not read", S.verdict_t166(0.29, 0.05, 0.49, 0.12))
        self.assertIn("tolerate the", S.verdict_t166(0.29, 0.05, 0.49, 0.245))
        self.assertIn("does not matter", S.verdict_t166(0.04, 0.0, 0.49, 0.12))

    def test_drop_uses_the_lower_view(self):
        ents = [("g00", "brain"), ("g01", "lr")]
        unmoved = {"g00|brain": {"T1": 0.8, "FLAIR": 0.6}, "g01|lr": {"T1": 0.5, "FLAIR": 0.9}}
        moved = {"g00|brain": {"T1": 0.2, "FLAIR": 0.5}, "g01|lr": {"T1": 0.4, "FLAIR": 0.1}}
        self.assertAlmostEqual(S.drop(unmoved, moved, ents), np.median([0.6 - 0.2, 0.5 - 0.1]))


class GatherTests(unittest.TestCase):
    def test_gather_all_is_stage_165s_gather(self):
        import crop_readout as R

        rng = np.random.default_rng(0)
        arr = rng.random((5, 12, 12, 12)).astype(np.float32)
        shifts = rng.integers(-2, 3, (5, 3))
        masks = {"a": rng.random((12, 12, 12)) > 0.7, "b": rng.random((12, 12, 12)) > 0.5}
        out = S.gather_all(arr, shifts, masks)
        for c, m in masks.items():
            np.testing.assert_array_equal(out[c], R.gather(arr, shifts, m))


if __name__ == "__main__":
    unittest.main()
