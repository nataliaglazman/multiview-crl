"""Stage 283: the rules' code on made-up rows, and the gate reader.

    python -m unittest causal/stage283/test_score283.py     (from out/burden_feasibility_20261102)
"""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates283 as G  # noqa: E402
import score283 as S  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "spot", "thickness", "temporal", "lr", "sulcal"]
BOTH = {"h": "above", "l": "below"}


def row(complete, lost=None, r2=0.8):
    shares = [0.0] * 8
    for name, value in (lost or {}).items():
        shares[NAMES.index(name)] = value
    view = {"lost_shares": shares, "r2": [r2] * 8}
    return {"complete": complete, "T1": view, "FLAIR": view, "names": NAMES}


def arm(label, complete, lost=None, n=10):
    return {f"{label}_s{6 + i}": row(i < complete, None if i < complete else lost) for i in range(n)}


class Rules(unittest.TestCase):
    def test_r1_words(self):
        def word(lost, complete=6):
            return S.r1(list(arm("l_c9", complete, lost).values()), NAMES)["word"]

        self.assertEqual(word({"spot": 0.7, "burden": 0.2}), S.SPOT)
        self.assertEqual(word({"spot": 0.5, "burden": 0.5}), S.SPOT)
        self.assertEqual(word({"spot": 0.4, "burden": 0.5}), S.SHARED)
        self.assertEqual(word({"spot": 0.1, "burden": 0.8}), S.BURDEN)
        self.assertEqual(word({"spot": 0.2, "burden": 0.3, "sulcal": 0.5}), S.MIXED)
        self.assertEqual(word({"spot": 0.9}, complete=9), S.HELD)

    def test_r2_the_stages_reading(self):
        def reading(high, low, classes=BOTH):
            return S.r2({"h": {"word": high}, "l": {"word": low}}, classes)

        self.assertEqual(reading(S.BURDEN, S.SPOT), S.WEAKER)
        self.assertEqual(reading(S.BURDEN, S.BURDEN), S.STAYS)
        self.assertEqual(reading(S.SPOT, S.BURDEN), S.STAYS)  # the notes' order: L's reading comes first
        self.assertEqual(reading(S.SPOT, S.SPOT), S.STRONGER)
        self.assertEqual(reading(S.BURDEN, S.SHARED), S.UNDECIDED)
        self.assertEqual(reading(S.BURDEN, S.SHARED, {"h": "above", "l": "equal"}), S.WEAKER + " (at equal image effect)")
        self.assertEqual(reading(S.HELD, S.SPOT), S.UNDECIDED)
        self.assertEqual(reading(S.MIXED, S.SPOT), S.UNDECIDED)
        self.assertTrue(S.r2({"l": {"word": S.SPOT}}, {"l": "below"}).startswith("not read: H did not pass"))
        self.assertTrue(S.r2({"l": {"word": S.SPOT}}, BOTH).startswith("not read: a bank has no"))

    def test_r3_pools_and_flags_a_part_lost_at_either_width(self):
        out = S.r3({"h": (5, 10, 10, 10), "l": (4, 10, 9, 10)})
        self.assertEqual(out["pooled"], [9, 20, 19, 20])
        self.assertLess(out["p"], 0.05)
        self.assertFalse(out["banks"]["h"]["lost_at_either_width"])
        self.assertTrue(S.r3({"l": (0, 10, 2, 10)})["banks"]["l"]["lost_at_either_width"])
        self.assertEqual(S.r3({"h": (8, 10, 9, 10)})["word"], "no width effect shown")
        self.assertTrue(S.r3({})["word"].startswith("not read"))

    def test_verdicts_end_to_end(self):
        rows = {**arm("h_c9", 5, {"burden": 0.7, "spot": 0.05}), **arm("h_c11", 10),
                **arm("l_c9", 4, {"spot": 0.8, "burden": 0.1}), **arm("l_c11", 9, {"spot": 0.9})}
        report = S.verdicts(rows, NAMES, BOTH)
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["R1"]["h"]["word"], S.BURDEN)
        self.assertEqual(report["R1"]["l"]["word"], S.SPOT)
        self.assertEqual(report["R2"], S.WEAKER)
        self.assertEqual(report["R3"]["pooled"], [9, 20, 19, 20])
        self.assertEqual(report["arms"]["l_c9"]["complete"], 4)
        text = S.show(report, rows, NAMES, BOTH)
        self.assertIn("R2: the weaker local feature is the one lost", text)
        self.assertIn("l_c9_s10", text)
        del rows["l_c11_s15"]
        self.assertEqual(S.verdicts(rows, NAMES, BOTH)["missing"], ["l_c11"])
        self.assertEqual(S.verdicts(rows, NAMES, {"l": "below"})["R2"][:9], "not read:")

    def test_names_and_arms(self):
        self.assertEqual(S.arm_of("h_c11_s15"), "h_c11")
        self.assertEqual(len(S.ARMS) * len(S.SEEDS), 40)
        self.assertIn("fixedpos_s283l_abl_codebatch_predict1_c9_20k_a100_s6", S.run_name("l", 9, 6))


class Gates(unittest.TestCase):
    def setUp(self):
        cell = {"subjects": 0, "records_differ": [],
                "t1_04": {"most_changed_voxels": 300, "farthest_from_centre": 4.9, "unchanged_subjects": 0, "largest_change": 1.0},
                "flair": {"most_changed_voxels": 300, "farthest_from_centre": 5.0, "unchanged_subjects": 1, "largest_change": 1.0}}
        sizes = {"train": 2000, "val": 400, "test": 1000}
        self.meta = {"spot": {"gain": 0.275, "radius": 0.09}, "sizes": [2000, 400, 1000],
                     "redrawn_against_main_bank": {s: [0, n] for s, n in sizes.items()},
                     "against_main_bank": {s: {**cell, "subjects": n} for s, n in sizes.items()}}
        e = lambda t1, flair: {"T1": {"E": t1}, "FLAIR": {"E": flair}, "E": min(t1, flair)}  # noqa: E731
        self.effect = {"parts": {"spot": e(0.40, 1.0), "burden": e(0.89, 2.2), "sulcal": e(26.5, 102.0)}}
        self.readable = {"names": NAMES, "lower_view": [0.9, 0.8, 0.62, 0.55, 0.7, 0.8, 0.9, 0.8],
                         "views": {"T1": {"r2": [0.9] * 8}, "FLAIR": {"r2": [0.9] * 8}}}

    def gates(self, letter="l", raised=False):
        return G.bank_gates(letter, self.meta, self.effect, self.readable, 0.89, raised)

    def test_a_good_bank_passes(self):
        row = self.gates()
        self.assertTrue(row["K1"] and row["K2"] and row["K3"] and row["passes"])
        self.assertEqual(row["class"], "below")
        self.assertEqual(row["views_without_a_change"], 3)
        self.assertIn("passes", G.show("l", row))

    def test_k1(self):
        self.meta["against_main_bank"]["val"]["records_differ"] = ["zc"]
        self.assertFalse(self.gates()["K1"])
        self.meta["against_main_bank"]["val"]["records_differ"] = []
        self.meta["against_main_bank"]["test"]["flair"]["farthest_from_centre"] = 20.0
        self.assertFalse(self.gates()["K1"])
        self.meta["against_main_bank"]["test"]["flair"]["farthest_from_centre"] = 5.0
        self.meta["against_main_bank"]["train"]["subjects"] = 3  # a --limit build is not the bank
        self.assertFalse(self.gates()["K1"])

    def test_k2_classes(self):
        self.assertFalse(self.gates("h")["K2"])  # H must measure above
        self.effect["parts"]["spot"]["E"] = 0.89 * 3.5
        self.assertTrue(self.gates("h")["K2"])
        self.assertFalse(self.gates("l")["K2"])
        self.effect["parts"]["spot"]["E"] = 0.89 * 0.7
        self.assertFalse(self.gates("l")["K2"])  # equal, and the gain was not raised
        row = self.gates("l", raised=True)
        self.assertTrue(row["K2"])
        self.assertEqual(row["class"], "equal")
        self.effect["parts"]["burden"]["E"] = 1.2
        self.assertFalse(self.gates("l", raised=True)["K2"])  # burden's own effect moved

    def test_k3_needs_both_local_parts_in_the_scans(self):
        self.readable["lower_view"][3] = 0.45
        self.assertFalse(self.gates()["K3"])
        self.readable["lower_view"][3] = 0.6
        self.readable["lower_view"][2] = 0.5
        self.assertFalse(self.gates()["K3"])


if __name__ == "__main__":
    unittest.main()
