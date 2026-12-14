"""Tests for stage 152's conditional read map. On a toy where factor e, shown only in crop R3, is a strong non-linear
function of factor a, which every crop shows, the crops R1 and R2 read e's direction (held-out R2 about .36). Stage 149's
map then puts e's direction into a's piece and loses e; the conditional map recovers every piece."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cond_map as C  # noqa: E402

M, R, G = C.M, C.R, C.G
CROPS = ["R1", "R2", "R3"]
PIECES = [{"signature": ["R1", "R2", "R3"], "factors": ["a"]}, {"signature": ["R1"], "factors": ["b"]},
          {"signature": ["R2"], "factors": ["c"]}, {"signature": ["R3"], "factors": ["e"]}]


def toy(seed=0, n=1000, k=0.6):
    """Factors a, b (linear in a), c, e (k of its sd from a**2); crops R1 {a, b}, R2 {a, c}, R3 {a, e} as cosines (stage
    149's toy with k raised from .25 to .6)."""
    rng = np.random.default_rng(seed)
    a, c = rng.standard_normal(n), rng.standard_normal(n)
    b = 0.6 * a + 0.8 * rng.standard_normal(n)
    e = k * (a ** 2 - 1) / np.sqrt(2) + np.sqrt(1 - k * k) * rng.standard_normal(n)
    f = np.column_stack([a, b, c, e])

    def crop(cols, scales, m=30):
        w = rng.standard_normal((len(cols), m)) * np.array(scales)[:, None]
        return np.cos(f[:, cols] @ w + rng.uniform(0, 6.28, m)) + 0.05 * rng.standard_normal((n, m))

    crops = {"R1": crop([0, 1], [1.2, 0.5]), "R2": crop([0, 2], [1.5, 1.0]), "R3": crop([0, 3], [1.5, 1.0])}
    return f, crops, f @ np.linalg.qr(rng.standard_normal((4, 4)))[0]


def linear_residual(f, j, given):
    x = np.column_stack([np.ones(len(f)), f[:, given]]) if given else np.ones((len(f), 1))
    return f[:, j] - x @ np.linalg.lstsq(x, f[:, j], rcond=None)[0]


def projector(basis):
    return basis @ basis.T


class ConditionalMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f, cls.crops, code = toy()
        cls.zw = R.whiten(code, R.REVISIONS[1])
        cls.reads = {s: C.read([cls.crops[c] for c in CROPS if c in s], cls.zw)
                     for s in C.needed_sets(CROPS, PIECES)}
        cls.plain = {r: C.plain(*cls.reads[frozenset([r])])[0] for r in CROPS}

    def test_needed_sets(self):
        expected = {frozenset(s) for s in (["R1"], ["R2"], ["R3"], ["R2", "R3"], ["R1", "R3"], ["R1", "R2"],
                                           ["R1", "R2", "R3"])}
        self.assertEqual(C.needed_sets(CROPS, PIECES), expected)
        hand = [{"signature": s} for s in (list("VLTC"), list("VL"), list("TC"), ["L"], ["T"])]
        self.assertEqual(len(C.needed_sets(list("VLTC"), hand)), 11)

    def test_grid(self):
        self.assertEqual(C.grid(1), {"alpha": list(G.GRID["alpha"]), "gamma": list(G.GRID["gamma"])})
        self.assertEqual(C.grid(4)["gamma"], [g / 4 for g in G.GRID["gamma"]])

    def test_one_crop_read_is_stage_149s(self):
        basis, r2, e, c = M.read_subspace(self.crops["R1"], self.zw)
        mine, mine_r2 = C.plain(*self.reads[frozenset(["R1"])])
        np.testing.assert_allclose(mine_r2, r2, atol=1e-10)
        np.testing.assert_allclose(projector(mine), projector(basis), atol=1e-8)

    def test_leak_and_stage_149_fails(self):
        self.assertEqual({r: b.shape[1] for r, b in self.plain.items()}, {"R1": 3, "R2": 3, "R3": 2})
        found = R.find_pieces(self.plain, PIECES)
        self.assertEqual(found[0].shape[1], 2)  # a's piece takes e's direction
        self.assertEqual(found[3].shape[1], 0)  # and e is lost

    def test_conditional_pieces_read_their_factors(self):
        found = C.conditional_pieces(self.reads, CROPS, PIECES)
        self.assertEqual([d.shape[1] for d in found], [1, 1, 1, 1])
        for d, (j, given) in zip(found, ((0, []), (1, [0]), (2, [0]), (3, [0]))):
            r = abs(np.corrcoef((self.zw @ d)[:, 0], linear_residual(self.f, j, given))[0, 1])
            self.assertGreater(r, 0.95)

    def test_beyond_with_nothing_outside_is_the_plain_read(self):
        e, c = self.reads[frozenset(["R3"])]
        basis, gain = C.beyond(c, e, c)
        np.testing.assert_allclose(projector(basis), projector(self.plain["R3"]), atol=1e-8)
        np.testing.assert_allclose(gain, np.sort(C.plain(e, c)[1])[::-1], atol=1e-10)

    def test_profile(self):
        found = C.conditional_pieces(self.reads, CROPS, PIECES)
        added, read_all = C.profile(found[3], self.reads, CROPS, PIECES[3])
        self.assertGreater(added["R3"], 0.5)
        self.assertGreater(read_all["R1"], 0.2)  # the leak stage 149 counts
        self.assertLess(read_all["R1"], 0.6)

    def test_gate_and_rule(self):
        def ceiling(a, b):
            return {"codes": [{"family": "CEILING_A", "recovered": a}, {"family": "CEILING_B", "recovered": b}]}

        self.assertEqual(C.gate(ceiling([1] * 5, [1] * 5)), ([1] * 5, True, True))
        kept, passed, fixed = C.gate(ceiling([1, 1, 1, 1, 0], [1, 1, 1, 1, 1]))
        self.assertEqual((kept, passed, fixed), ([1, 1, 1, 1, 0], True, False))
        self.assertFalse(C.gate(ceiling([1, 1, 1, 0, 0], [1] * 5))[1])
        self.assertEqual(C.rule_d1(True, True), "conditioning fixes the map")
        self.assertTrue(C.rule_d1(True, False).startswith("it passes the gate"))
        self.assertTrue(C.rule_d1(False, False).startswith("the conditional map fails"))


if __name__ == "__main__":
    unittest.main()
