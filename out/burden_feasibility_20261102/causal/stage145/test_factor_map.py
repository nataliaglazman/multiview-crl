"""Tests for stage 145's factor map: signatures, pieces, the lattice above each piece, and rule A's counts."""

import unittest

import factor_map as F


def regions_from(shows):
    """Unique R2 tables where `shows[r]` lists the factors at .5 in crop r, every other factor at 0."""
    return {r: {v: {"unique": {f: (0.5 if f in fs else 0.0) for f in F.G.NAMES}} for v in F.VIEWS}
            for r, fs in shows.items()}


class SignatureTests(unittest.TestCase):
    def setUp(self):
        self.regions = regions_from({
            "V": ["brain", "ventricle"],
            "L": ["brain", "ventricle", "burden"],
            "T": ["brain", "thickness", "temporal", "lr", "sulcal"],
            "C": ["brain", "thickness", "lr", "sulcal"],
        })

    def test_signatures(self):
        sig = F.signatures(self.regions, F.CROPS)
        self.assertEqual(sig["brain"], ["V", "L", "T", "C"])
        self.assertEqual(sig["ventricle"], ["V", "L"])
        self.assertEqual(sig["burden"], ["L"])
        self.assertEqual(sig["thickness"], ["T", "C"])

    def test_one_view_below_threshold_does_not_show(self):
        self.regions["L"]["FLAIR"]["unique"]["burden"] = 0.05
        self.assertEqual(F.signatures(self.regions, F.CROPS)["burden"], [])

    def test_pieces_and_above(self):
        pieces = F.pieces_from(F.signatures(self.regions, F.CROPS))
        self.assertEqual([p["factors"] for p in pieces],
                         [["brain"], ["ventricle"], ["thickness", "lr", "sulcal"], ["burden"], ["temporal"]])
        up = F.above(pieces)
        self.assertEqual(up[0], [])
        self.assertEqual(up[1], ["brain"])
        self.assertEqual(up[2], ["brain"])
        self.assertEqual(sorted(up[3]), ["brain", "ventricle"])
        self.assertEqual(sorted(up[4]), ["brain", "lr", "sulcal", "thickness"])

    def test_unseen(self):
        self.regions["T"]["T1"]["unique"]["temporal"] = 0.0
        sig = F.signatures(self.regions, F.CROPS)
        self.assertEqual(F.unseen(sig), ["temporal"])
        self.assertNotIn("temporal", [f for p in F.pieces_from(sig) for f in p["factors"]])

    def test_rule_a(self):
        self.assertTrue(F.rule_a(5).startswith("crops separate"))
        self.assertTrue(F.rule_a(3).startswith("they do not"))
        self.assertTrue(F.rule_a(4).startswith("unresolved"))


if __name__ == "__main__":
    unittest.main()
