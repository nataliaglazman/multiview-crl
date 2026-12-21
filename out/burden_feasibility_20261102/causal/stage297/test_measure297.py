"""Tests for stage 297's rules on made-up numbers (no stored value of the stage's question is asserted here).

    cd out/burden_feasibility_20261102 && python -m unittest causal/stage297/test_measure297.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import measure297 as M  # noqa: E402


def row(bank, part, value, held_m=10, held_w=10, read_m=0.9):
    return {"bank": bank, "part": part, "E": value, "P": value, "V": value, "R": value,
            "held_m": held_m, "n_m": 10, "read_m": read_m, "held_w": held_w, "n_w": 10, "read_w": read_m}


def table(sulcal, spot, burden, extra=()):
    rows = [row("S1", "sulcal", sulcal, 0, 0, -0.1), row("S1", "burden", burden * 1.1),
            row("L", "spot", spot, 1, 4, 0.3), row("L", "burden", burden, 7, 10, 0.5),
            row("main", "burden", burden * 1.2, 6, 10, 0.55), row("H", "burden", burden * 1.3, 7, 10, 0.46)]
    for bank in ("main", "S1", "H", "L"):
        rows.append(row(bank, "brain", 1000.0))
    return rows + list(extra)


class Strength(unittest.TestCase):
    def test_smaller_view_and_per_voxel(self):
        cell = {"T1": {"E": 4.0, "N": 100.0, "peak": 0.5}, "FLAIR": {"E": 9.0, "N": 900.0, "peak": 0.3}}
        s = M.strength(cell)
        self.assertEqual(s["E"], 4.0)
        self.assertEqual(s["P"], 0.3)
        self.assertAlmostEqual(s["V"], 0.1)  # FLAIR: sqrt(9 / 900) = 0.1 is below T1's sqrt(4 / 100) = 0.2

    def test_spread_change_has_less_per_voxel_at_equal_total(self):
        spot = {v: {"E": 1.0, "N": 50.0, "peak": 0.3} for v in M.VIEWS}
        spread = {v: {"E": 1.0, "N": 700.0, "peak": 0.05} for v in M.VIEWS}
        self.assertEqual(M.strength(spot)["E"], M.strength(spread)["E"])
        self.assertGreater(M.strength(spot)["V"], 3 * M.strength(spread)["V"])


class Held(unittest.TestCase):
    def test_both_views_must_reach_the_bar(self):
        rows = [{"T1": {"r2": [0.5]}, "FLAIR": {"r2": [0.39]}}, {"T1": {"r2": [0.40]}, "FLAIR": {"r2": [0.41]}}]
        count, n, mean = M.held(rows, 0)
        self.assertEqual((count, n), (1, 2))
        self.assertAlmostEqual(mean, (0.445 + 0.405) / 2)


class Rules(unittest.TestCase):
    def test_m1_orders(self):
        r = M.m1(table(0.03, 0.10, 0.13), "P")
        self.assertTrue(r["passes"])
        self.assertEqual(r["reading"], "orders the weak features")
        self.assertAlmostEqual(r["burden"], 0.13)  # the smallest burden value over the banks

    def test_m1_reversed_when_the_spread_feature_is_above_the_spot(self):
        r = M.m1(table(0.83, 0.38, 0.89), "E")
        self.assertFalse(r["passes"])
        self.assertEqual(r["reading"], "reversed")
        self.assertEqual(r["steps"], ("reversed", "up"))

    def test_m1_tied_below_the_factor(self):
        r = M.m1(table(0.03, 0.10, 0.12), "P")  # 0.12 / 0.10 = 1.2, under 1.25
        self.assertFalse(r["passes"])
        self.assertEqual(r["reading"], "tied")

    def test_step_edges(self):
        self.assertEqual(M.step(1.0, 1.25), "up")
        self.assertEqual(M.step(1.0, 1.24), "tied")
        self.assertEqual(M.step(1.0, 0.8), "reversed")
        self.assertEqual(M.step(1.0, 0.81), "tied")

    def test_m3_counts_always_held_parts_at_or_below_the_weak_spot(self):
        ok = M.m3(table(0.03, 0.10, 0.13), "P")
        self.assertTrue(ok["passes"])
        bad = M.m3(table(0.03, 0.10, 0.13, extra=[row("main", "lr", 0.09)]), "P")
        self.assertEqual(bad["alarms"], ["main lr"])
        self.assertFalse(bad["passes"])
        # a part that is not always held is no false alarm, and L's spot itself is not counted
        self.assertTrue(M.m3(table(0.03, 0.10, 0.13, extra=[row("H", "x", 0.05, 3, 6)]), "P")["passes"])

    def test_m2_bank_agreement_and_tie_break(self):
        rows = table(0.03, 0.10, 0.13)
        r = M.m2(rows, "P")
        self.assertTrue(r["banks"]["S1"]["agrees"])  # sulcal has the smallest value and is held least
        self.assertTrue(r["banks"]["L"]["agrees"])
        self.assertGreater(r["spearman"], 0)
        tie = [row("main", "a", 1.0, 10, 10, 0.9), row("main", "b", 2.0, 10, 10, 0.5)]
        both = M.m2(tie + [row(b, "a", 1.0) for b in ("S1", "H", "L")], "P")
        self.assertEqual(both["banks"]["main"]["held_least"], "b")  # a tie in the count goes to the lower read
        self.assertFalse(both["banks"]["main"]["agrees"])

    def test_cuts_and_zones(self):
        c1, c2 = M.cuts(table(0.04, 0.09, 0.16), "P")
        self.assertAlmostEqual(c1, 0.06)
        self.assertAlmostEqual(c2, 0.12)
        self.assertEqual(M.zone(0.05, c1, c2), "0-2 of ten")
        self.assertEqual(M.zone(0.06, c1, c2), "3-7 of ten")
        self.assertEqual(M.zone(0.119, c1, c2), "3-7 of ten")
        self.assertEqual(M.zone(0.12, c1, c2), "8-10 of ten")


if __name__ == "__main__":
    unittest.main()
