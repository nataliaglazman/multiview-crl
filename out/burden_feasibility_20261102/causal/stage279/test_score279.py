"""Stage 279: the rules' code (amendment A1) on made-up rows, and the gate reader.

    python -m unittest causal/stage279/test_score279.py     (from out/burden_feasibility_20261102)
"""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates as G  # noqa: E402
import score279 as S  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
CLASSES = {"s1": "equal", "s2": "below", "t": "equal", "v": "below"}


def row(complete, lost=None, r2=0.8):
    shares = [0.0] * 7
    for name, value in (lost or {}).items():
        shares[NAMES.index(name)] = value
    view = {"lost_shares": shares, "r2": [r2] * 7}
    return {"complete": complete, "T1": view, "FLAIR": view, "names": NAMES}


def arm(label, complete, lost=None, n=10):
    return {f"{label}_s{6 + i}": row(i < complete, None if i < complete else lost) for i in range(n)}


class Rules(unittest.TestCase):
    def test_r1_words_and_what_each_class_predicts(self):
        def word(lost, kind, complete=6):
            cell = S.r1(list(arm("s1_c8", complete, lost).values()), "sulcal", NAMES, kind)
            return cell["word"], cell["follows"]

        self.assertEqual(word({"sulcal": 0.7, "burden": 0.2}, "below"), (S.MOVED, True))
        self.assertEqual(word({"sulcal": 0.4, "burden": 0.5}, "below"), (S.SHARED, False))
        self.assertEqual(word({"sulcal": 0.4, "burden": 0.5}, "equal"), (S.SHARED, True))
        self.assertEqual(word({"sulcal": 0.1, "burden": 0.8}, "equal"), (S.STAYED, False))
        self.assertEqual(word({"sulcal": 0.2, "burden": 0.3, "ventricle": 0.5}, "equal"), (S.MIXED, False))
        self.assertEqual(word({"sulcal": 0.9}, "below", complete=9), (S.HELD, False))

    def test_r2_pools_and_flags_a_part_lost_at_either_width(self):
        out = S.r2({"s1": (6, 10, 10, 10), "s2": (7, 10, 10, 10), "t": (0, 10, 1, 10)})
        self.assertEqual(out["pooled"], [13, 30, 21, 30])
        self.assertLess(out["p"], 0.05)
        self.assertTrue(out["banks"]["t"]["lost_at_either_width"])
        self.assertFalse(out["banks"]["s1"]["lost_at_either_width"])
        self.assertEqual(S.r2({"s1": (8, 10, 9, 10)})["word"], "no width effect shown")
        self.assertTrue(S.r2({})["word"].startswith("not read"))

    def test_r3_main_bank_against_s1(self):
        main = list(arm("m_c8", 6, {"sulcal": 0.15, "burden": 0.65}).values())
        self.assertEqual(S.r3(main, list(arm("s1_c8", 6, {"sulcal": 0.45, "burden": 0.4}).values()), NAMES)["word"],
                         "the share rose with the lowered effect")
        self.assertEqual(S.r3(main, list(arm("s1_c8", 6, {"sulcal": 0.25, "burden": 0.6}).values()), NAMES)["word"],
                         "the share did not rise")
        self.assertTrue(S.r3(main, list(arm("s1_c8", 9, {"sulcal": 0.9}).values()), NAMES)["word"].startswith("not read"))
        self.assertTrue(S.r3([], main, NAMES)["word"].startswith("not read"))

    def test_r4(self):
        yes, no = {"follows": True, "word": S.MOVED}, {"follows": False, "word": S.HELD}
        stayed = {"follows": False, "word": S.STAYED}
        self.assertTrue(S.r4({"s1": yes, "s2": yes, "t": yes, "v": yes}).startswith("the part lost is the one"))
        self.assertTrue(S.r4({"s1": yes, "s2": yes, "v": yes}).startswith("the part lost is the one"))  # T dropped at its gates
        self.assertEqual(S.r4({"s1": yes, "s2": yes, "t": no, "v": no}), "it holds for the smooth feature only")
        self.assertEqual(S.r4({"s1": yes, "s2": yes}), "it holds for the smooth feature only")
        self.assertTrue(S.r4({"s1": stayed, "s2": yes, "t": stayed, "v": no}).startswith("the failure is about burden"))
        self.assertTrue(S.r4({"s1": yes, "s2": no, "t": yes, "v": yes}).startswith("no general reading"))
        self.assertTrue(S.r4({}).startswith("not read"))

    def test_verdicts_end_to_end(self):
        rows = {}
        for letter, part, share in (("s1", "sulcal", 0.4), ("s2", "sulcal", 0.8), ("t", "temporal", 0.45), ("v", "ventricle", 0.7)):
            rows.update(arm(f"{letter}_c8", 6, {part: share, "burden": 0.9 - share}))
            rows.update(arm(f"{letter}_c10", 10))
        self.assertEqual(S.verdicts(rows, NAMES, CLASSES)["missing"], ["m_c8"])
        rows.update(arm("m_c8", 6, {"sulcal": 0.15, "burden": 0.65}))
        report = S.verdicts(rows, NAMES, CLASSES)
        self.assertEqual(report["missing"], [])
        self.assertNotIn("m", report["R1"])
        self.assertEqual(report["arms"]["m_c8"]["complete"], 6)
        self.assertEqual({k: v["word"] for k, v in report["R1"].items()},
                         {"s1": S.SHARED, "s2": S.MOVED, "t": S.SHARED, "v": S.MOVED})
        self.assertTrue(all(v["follows"] for v in report["R1"].values()))
        self.assertEqual(report["R2"]["pooled"], [24, 40, 40, 40])
        self.assertEqual(report["R3"]["word"], "the share rose with the lowered effect")
        self.assertTrue(report["R4"].startswith("the part lost is the one"))
        text = S.show(report, rows, NAMES, CLASSES)
        self.assertIn("R4:", text)
        self.assertIn("bank S1, 8 units: 6 of 10 complete", text)
        del rows["s1_c10_s6"]
        self.assertEqual(S.verdicts(rows, NAMES, CLASSES)["missing"], ["s1_c10"])
        # a bank that failed its gates is not read and not counted as missing
        only = {k: v for k, v in rows.items() if not k.startswith("v_")}
        self.assertNotIn("v", S.verdicts(only, NAMES, {k: v for k, v in CLASSES.items() if k != "v"})["R1"])

    def test_run_names(self):
        self.assertEqual(S.run_name("s1", 10, 6), "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s279s1"
                                                    "_abl_codebatch_predict1_c10_20k_a100_s6")
        self.assertEqual(S.arm_of("s1_c8_s15"), "s1_c8")
        self.assertEqual(len(S.ARMS) * len(S.SEEDS), 90)


class Gates(unittest.TestCase):
    def setUp(self):
        e = {"brain": (3331, 3941), "ventricle": (102, 29.2), "burden": (0.89, 2.21), "thickness": (598, 514),
             "temporal": (110, 91), "lr": (1384, 1649), "sulcal": (0.30, 1.05)}
        self.effect = {"parts": {n: {"T1": {"E": a}, "FLAIR": {"E": b}, "E": min(a, b)} for n, (a, b) in e.items()}}
        self.meta = {"redrawn_against_main_bank": {"train": [0, 2000], "val": [0, 400], "test": [0, 1000]},
                     "amps": {"sulcal": 0.0165}}
        self.readable = {"names": NAMES, "lower_view": [0.9, 0.8, 0.62, 0.6, 0.8, 0.9, 0.7],
                         "views": {"T1": {"r2": [0.9] * 7}, "FLAIR": {"r2": [0.9] * 7}}}

    def gates(self, letter="s2"):
        return G.bank_gates(letter, self.meta, self.effect, self.readable, 0.89)

    def test_a_bank_that_passes(self):
        out = self.gates()
        self.assertTrue(out["passes"])
        self.assertEqual(out["class"], "below")
        self.assertAlmostEqual(out["rho"], 0.30 / 0.89)

    def test_each_gate_can_fail(self):
        self.meta["redrawn_against_main_bank"]["test"] = [1, 1000]
        self.assertFalse(self.gates()["B1"])
        self.readable["lower_view"][6] = 0.4
        self.assertFalse(self.gates()["B3"])
        self.effect["parts"]["sulcal"]["E"] = 0.9  # equal, where below was designed
        self.assertFalse(self.gates()["B2"])
        self.effect["parts"]["sulcal"]["E"] = 0.3
        self.effect["parts"]["burden"]["E"] = 1.0  # burden moved against the main bank
        self.assertFalse(self.gates()["B2"])

    def test_a_raised_hard_edged_bank_keeps_its_measured_class(self):
        self.effect["parts"]["ventricle"] = {"T1": {"E": 3.0}, "FLAIR": {"E": 0.8}, "E": 0.8}
        self.effect["parts"]["sulcal"] = {"T1": {"E": 26.5}, "FLAIR": {"E": 102.0}, "E": 26.5}
        self.readable["lower_view"][1] = 0.6
        self.meta["amps"] = {"ventricle": 0.073}
        self.assertFalse(self.gates("v")["B2"])  # designed below, measured equal, amplitude as designed
        self.meta["amps"] = {"ventricle": 0.1095}
        out = self.gates("v")
        self.assertTrue(out["B2"] and out["amplitude_changed"])
        self.assertEqual(out["class"], "equal")
        self.effect["parts"]["ventricle"]["E"] = 2.5  # above burden by more than two times: dropped
        self.assertFalse(self.gates("v")["B2"])


if __name__ == "__main__":
    unittest.main()
