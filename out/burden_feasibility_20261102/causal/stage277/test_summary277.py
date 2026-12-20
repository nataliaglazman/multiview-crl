"""Tests for stage 277's reading (summary277.py) on made-up rows and logs.

    python -m unittest causal.stage277.test_summary277   # or, from causal/stage277: python -m unittest test_summary277
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summary277 as S  # noqa: E402

STAGE116 = S.D / "causal" / "stage116"


def row(complete, holds=None, value=0.6):
    holds = complete if holds is None else holds
    k = value if complete else 0.2
    lin = value if holds else 0.1
    return {"path": "x", "T1": {"kernel": [k, k + 0.01], "linear": [lin, lin]},
            "FLAIR": {"kernel": [k, k + 0.02], "linear": [lin, lin]}, "holds_kernel": complete, "holds_linear": holds}


def log(done=True, first=10.0, last=0.3):
    lines = ["2026-12-20 18:00:00 header", "step     0 code volume R2 ...", f"step    50 global {first:.3f} 0.26s/step"]
    lines += [f"step 20000 global {last:.3f} 0.26s/step", "step 20000 code volume R2 T1 +0.9 ..."]
    if done:
        lines.append("DONE")
    return "\n".join(lines) + "\n"


def references():
    """R8 and R10 rows as stage 116 stored them, under this stage's labels."""
    out = {}
    for prefix, (file, old, seeds) in S.STAGE116.items():
        stored = json.loads((STAGE116 / file).read_text())
        for s in seeds:
            out[f"{prefix}_s{s}"] = stored[f"{old}_s{s}"]
    return out


class Rules(unittest.TestCase):
    def test_rule_a_boundaries(self):
        self.assertEqual([S.rule_a(k) for k in (10, 9, 8, 7, 3, 2, 0)],
                         ["reliable", "reliable", "unresolved", "no change", "no change", "worse", "worse"])

    def test_rule_b_boundaries(self):
        self.assertEqual([S.rule_b(k) for k in (10, 9, 8, 7, 0)], ["stay", "stay", "unresolved", "loses", "loses"])

    def test_answer(self):
        self.assertEqual(S.answer("reliable", "stay"), "E's network improves the synthetic outcome")
        self.assertEqual(S.answer("no change", "stay"), "no better")
        self.assertEqual(S.answer("worse", "stay"), "worse (worse at 8 units)")
        self.assertEqual(S.answer("no change", "loses"), "worse (loses completeness at 10 units)")
        self.assertEqual(S.answer("worse", "loses"), "worse (worse at 8 units; loses completeness at 10 units)")
        self.assertTrue(S.answer("unresolved", "stay").startswith("as it stands"))
        self.assertTrue(S.answer("reliable", "unresolved").startswith("as it stands"))
        self.assertTrue(S.answer("reliable", "loses").startswith("worse"))

    def test_log_gates(self):
        self.assertEqual(S.log_gates(log()), (True, True, 10.0, 0.3))
        self.assertFalse(S.log_gates(log(done=False))[0])
        self.assertFalse(S.log_gates(log(last=5.1))[1])
        self.assertTrue(S.log_gates(log(last=5.0))[1])
        self.assertEqual(S.log_gates("")[:2], (False, False))


class Reading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "stage"
        self.logs = Path(self.tmp.name) / "logs"
        self.folder.mkdir()
        self.logs.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, e8_complete, e10_complete, e8_holds=None, logs=None, drop=()):
        a8 = {k: v for k, v in references().items() if k.startswith("r8_")}
        a10 = {k: v for k, v in references().items() if k.startswith("r10_")}
        for i, s in enumerate(S.E8_SEEDS):
            if f"e8_s{s}" not in drop:
                a8[f"e8_s{s}"] = row(i < e8_complete, None if e8_holds is None else i < e8_holds)
        for i, s in enumerate(S.E10_SEEDS):
            if f"e10_s{s}" not in drop:
                a10[f"e10_s{s}"] = row(i < e10_complete)
        (self.folder / "a8.json").write_text(json.dumps(a8))
        (self.folder / "a10.json").write_text(json.dumps(a10))
        logs = logs or {}
        for units, seeds in ((8, S.E8_SEEDS), (10, S.E10_SEEDS)):
            for s in seeds:
                (self.logs / f"{S.run_name(units, s)}.log").write_text(logs.get((units, s), log()))

    def read(self):
        return S.read(self.folder, logs=self.logs, stage116=STAGE116)

    def test_reference_rows_pass_gate_g(self):
        self.assertEqual(S.gate_g(references(), {p: json.loads((STAGE116 / f).read_text())
                                                 for p, (f, _, _) in S.STAGE116.items()}), [])

    def test_no_better(self):
        self.write(5, 10, e8_holds=3)
        result, text = self.read()
        self.assertTrue(result["readable"])
        self.assertEqual(result["words"], {"a": "no change", "a_linear": "no change", "b": "stay", "b_linear": "stay"})
        self.assertEqual(result["answer"], "no better")
        self.assertEqual(result["r8"]["kernel"], [6, 10, 11, 12, 13, 15])
        self.assertEqual(result["r8"]["linear"], [6, 10, 11, 12, 13])
        self.assertEqual(len(result["r10"]["kernel"]), 15)
        self.assertIn("gate G passes", text)

    def test_improves_and_disagreement(self):
        self.write(9, 9, e8_holds=4)
        result, text = self.read()
        self.assertEqual(result["answer"], "E's network improves the synthetic outcome")
        self.assertEqual(result["words"]["a_linear"], "no change")
        self.assertIn("the two readings disagree", text)

    def test_worse(self):
        self.write(2, 7)
        result, _ = self.read()
        self.assertEqual(result["answer"], "worse (worse at 8 units; loses completeness at 10 units)")

    def test_unresolved(self):
        self.write(8, 10)
        result, _ = self.read()
        self.assertTrue(result["answer"].startswith("as it stands"))

    def test_gate_t_missing_run(self):
        self.write(9, 10, logs={(8, 6): log(done=False)})
        result, text = self.read()
        self.assertFalse(result["readable"])
        self.assertIn("RULE A NOT READ", text)
        self.assertEqual(result["arms"]["e8"]["missing"], [6])
        self.assertEqual(result["words"]["b"], "stay")

    def test_gate_t_unscored_run(self):
        self.write(9, 10, drop=("e10_s70",))
        result, text = self.read()
        self.assertFalse(result["readable"])
        self.assertIn("RULE B NOT READ", text)

    def test_gate_l_counts_as_not_complete(self):
        self.write(9, 10, logs={(8, 6): log(last=9.0)})
        result, text = self.read()
        self.assertEqual(result["arms"]["e8"]["unlearned"], [6])
        self.assertNotIn(6, result["arms"]["e8"]["complete"])
        self.assertEqual(result["words"]["a"], "unresolved")
        self.assertIn("gate L fails for E8 s6", text)

    def test_gate_g_fails_on_a_changed_reference(self):
        self.write(5, 10)
        a8 = json.loads((self.folder / "a8.json").read_text())
        a8["r8_s7"] = row(True)
        (self.folder / "a8.json").write_text(json.dumps(a8))
        result, text = self.read()
        self.assertFalse(result["readable"])
        self.assertIn("GATE G FAILS", text)
        self.assertIn("r8_s7 kernel", text)


if __name__ == "__main__":
    unittest.main()
