"""Tests for stage 286's rule words (rules: causal/stage286/NOTES.md)."""
import json
import unittest

import rules286 as R


def row(vals, complete=True):
    return {"units": 8, "complete_kernel": complete, "complete_linear": complete,
            **{v: {"own_r2": dict(zip(R.NAMES, vals)), "kernel": [0.5, 0.5]} for v in R.VIEWS}}


class Rules(unittest.TestCase):
    def test_q_cuts(self):
        self.assertEqual(R.rule_q({s: row([0] * 7, s < 4) for s in range(5)})[2], "complete")
        self.assertEqual(R.rule_q({s: row([0] * 7, s < 1) for s in range(5)})[2], "not complete")
        self.assertEqual(R.rule_q({s: row([0] * 7, s < 2) for s in range(5)})[2], "mixed")
        self.assertEqual(R.rule_q({s: row([0] * 7, s < 9) for s in range(10)})[2], "complete")
        self.assertEqual(R.rule_q({s: row([0] * 7, s < 8) for s in range(10)})[2], "mixed")

    def test_f_words(self):
        a = {s: row([0.9, 0.3, 0.5, 0.5, 0.5, 0.5, 0.52]) for s in range(5)}
        a[0] = row([0.9, 0.3, 0.5, 0.5, 0.5, 0.5, 0.40])
        b = {s: row([0.7, 0.9, 0.5, 0.5, 0.6, 0.5, 0.45]) for s in range(10)}
        f = R.rule_f(a, b)
        self.assertEqual(f["brain"][1], "the regional code reads more")
        self.assertEqual(f["ventricle"][1], "the whole-brain code reads more")
        self.assertEqual(f["burden"][1], "level")
        self.assertEqual(f["temporal"][1], "the whole-brain code reads more")
        self.assertEqual(f["sulcal"][1], "unresolved")  # Δ +.07 but one seed below the other arm's best

    def test_answer(self):
        more = {f: (0.1, "the regional code reads more") if f == "brain" else (0.0, "level") for f in R.NAMES}
        self.assertTrue(R.answer(more, more).endswith("and not only through its width (brain)"))
        level = {f: (0.0, "level") for f in R.NAMES}
        self.assertTrue(R.answer(more, level).endswith("only through its width"))
        less = {f: (-0.1, "the whole-brain code reads more") if f == "burden" else (0.0, "level") for f in R.NAMES}
        self.assertEqual(R.answer(less, None), "it holds less (burden)")
        self.assertEqual(R.answer(level, level), "level")

    def test_gate_g_on_the_stage_277_reread(self):
        reads = json.loads((R.HERE / "run" / "gate_g10.json").read_text())
        a10 = json.loads((R.D / "causal" / "stage277" / "a10.json").read_text())
        self.assertEqual(R.gate_g(R.group(reads, "g10"), a10), [])


if __name__ == "__main__":
    unittest.main()
