"""Tests for stage 284's reading (summary284.py) on made-up rows and logs, with R8 as stage 116 stored it and stage
277's ten E8 rows as stage 277 stored them.

    python -m unittest test_summary284   # from causal/stage284
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summary284 as S  # noqa: E402

STAGE116 = S.D / "causal" / "stage116"
STAGE277 = S.D / "causal" / "stage277"
A277 = json.loads((STAGE277 / "a8.json").read_text())


def row(complete, holds=None, value=0.6):
    holds = complete if holds is None else holds
    k = value if complete else 0.0
    lin = value if holds else 0.0
    return {"path": "x", "T1": {"kernel": [k, k + 0.01], "linear": [lin, lin]},
            "FLAIR": {"kernel": [k, k + 0.02], "linear": [lin, lin]}, "holds_kernel": complete, "holds_linear": holds}


def log(done=True, first=10.0, last=0.5):
    lines = ["2026-12-21 08:30:00 header", "step     0 code volume R2 ...", f"step    50 global {first:.3f} 0.26s/step"]
    lines += [f"step 20000 global {last:.3f} 0.26s/step", "step 20000 code volume R2 T1 +0.9 ..."]
    if done:
        lines.append("DONE")
    return "\n".join(lines) + "\n"


def r8_rows():
    stored = json.loads((STAGE116 / S.R8_FILE).read_text())
    return {f"r8_s{s}": stored[f"{S.R8_OLD}_s{s}"] for s in S.R8_SEEDS}


def old_rows():
    return {f"e8_s{s}": A277[f"e8_s{s}"] for s in S.OLD_SEEDS}


class Rules(unittest.TestCase):
    def test_rule_a2_boundaries(self):
        self.assertEqual([S.rule_a2(k) for k in (20, 17, 16, 15, 8, 0)],
                         ["reliable", "reliable", "unresolved", "no change", "no change", "no change"])

    def test_rule_a2_is_rule_a_on_the_new_ten(self):
        for k_new in range(11):
            alone = S.S7.rule_a(k_new)
            self.assertEqual(S.rule_a2(8 + k_new), "no change" if alone == "worse" else alone, k_new)

    def test_stage277_counts(self):
        self.assertEqual(sorted(s for s in S.OLD_SEEDS if A277[f"e8_s{s}"]["holds_kernel"]), [6, 7, 8, 10, 12, 13, 14, 15])

    def test_gate_g(self):
        stored = json.loads((STAGE116 / S.R8_FILE).read_text())
        self.assertEqual(S.gate_g(r8_rows(), stored), [])
        changed = r8_rows()
        changed["r8_s7"] = row(True)
        self.assertTrue(any(p.startswith("r8_s7 kernel") for p in S.gate_g(changed, stored)))
        del changed["r8_s8"]
        self.assertIn("r8_s8 missing", S.gate_g(changed, stored))

    def test_gate_g2(self):
        self.assertEqual(S.gate_g2(old_rows(), A277), ([], 0.0))
        moved = json.loads(json.dumps(old_rows()))
        moved["e8_s6"]["T1"]["kernel"][0] += 1e-4
        problems, largest = S.gate_g2(moved, A277)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(largest, 1e-4, places=9)
        moved["e8_s9"] = row(True)
        problems, _ = S.gate_g2(moved, A277)
        self.assertTrue(any(p.startswith("e8_s9 kernel") for p in problems))


class Reading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "stage"
        self.logs = Path(self.tmp.name) / "logs"
        self.folder.mkdir()
        self.logs.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, new_complete, new_holds=None, logs=None, drop=(), change=None):
        a = {**r8_rows(), **old_rows()}
        for i, s in enumerate(S.NEW_SEEDS):
            if f"e8_s{s}" not in drop:
                a[f"e8_s{s}"] = row(i < new_complete, None if new_holds is None else i < new_holds)
        a.update(change or {})
        (self.folder / "a20.json").write_text(json.dumps(a))
        logs = logs or {}
        for s in S.SEEDS:
            (self.logs / f"{S.S7.run_name(8, s)}.log").write_text(logs.get(s, log()))

    def read(self):
        return S.read(self.folder, logs=self.logs, stage116=STAGE116, stage277=STAGE277)

    def test_reliable(self):
        self.write(9)
        result, text = self.read()
        self.assertTrue(result["readable"])
        self.assertEqual((result["k20"], result["k_new"]), (17, 9))
        self.assertEqual(result["words"]["a2"], "reliable")
        self.assertEqual(result["words"]["new_alone"], "reliable")
        self.assertEqual(result["r8"], {"kernel": [6, 10, 11, 12, 13, 15], "linear": [6, 10, 11, 12, 13]})
        self.assertIn("gate G passes", text)
        self.assertIn("gate G2 passes", text)
        self.assertIn("C4 must be reworded", text)

    def test_unresolved(self):
        self.write(8)
        result, _ = self.read()
        self.assertEqual((result["k20"], result["words"]["a2"]), (16, "unresolved"))

    def test_no_change(self):
        self.write(7)
        result, _ = self.read()
        self.assertEqual((result["k20"], result["words"]["a2"]), (15, "no change"))

    def test_worse_alone_reads_no_change(self):
        self.write(2)
        result, text = self.read()
        self.assertEqual(result["words"], {"a2": "no change", "a2_linear": "no change", "new_alone": "worse",
                                           "new_alone_linear": "worse"})
        self.assertIn("worse at the matched width", text)

    def test_linear_disagrees(self):
        self.write(10, new_holds=6)
        result, text = self.read()
        self.assertEqual((result["l20"], result["words"]["a2"], result["words"]["a2_linear"]),
                         (14, "reliable", "no change"))
        self.assertIn("the two readings disagree", text)

    def test_gate_t_unfinished(self):
        self.write(9, logs={20: log(done=False)})
        result, text = self.read()
        self.assertFalse(result["readable"])
        self.assertEqual(result["missing"], [20])
        self.assertIn("RULE A2 NOT READ", text)

    def test_gate_t_unscored(self):
        self.write(9, drop=("e8_s25",))
        result, text = self.read()
        self.assertFalse(result["readable"])
        self.assertIn("e8_s25  not scored", text)

    def test_gate_l_counts_as_not_complete(self):
        self.write(9, logs={16: log(last=9.0), 6: log(last=6.0)})
        result, text = self.read()
        self.assertEqual(result["unlearned"], [6, 16])
        self.assertEqual((result["k20"], result["words"]["a2"]), (15, "no change"))
        self.assertIn("gate L fails for s6, s16", text)

    def test_gate_g2_stops_the_reading(self):
        self.write(9, change={"e8_s11": row(True)})
        result, text = self.read()
        self.assertFalse(result["readable"])
        self.assertIn("GATE G2 FAILS", text)

    def test_gate_g_stops_the_reading(self):
        self.write(9, change={"r8_s14": row(True)})
        result, text = self.read()
        self.assertFalse(result["readable"])
        self.assertIn("GATE G FAILS", text)


if __name__ == "__main__":
    unittest.main()
