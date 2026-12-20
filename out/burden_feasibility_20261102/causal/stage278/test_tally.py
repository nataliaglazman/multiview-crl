"""Tests for stage 278's tally on made-up codes (no bank, no stored result).

    python -m unittest causal/stage278/test_tally.py   (from out/burden_feasibility_20261102)
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tally as T  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]


def made_up(seed=0, n=1000):
    rng = np.random.default_rng(seed)
    return rng, rng.standard_normal((n, 7))


class Directions(unittest.TestCase):
    def test_spectrum_matches_stage96(self):
        from nonlinear_complete import spectrum

        rng, own = made_up()
        predicted = own * rng.uniform(0.2, 0.9, 7) + 0.1 * rng.standard_normal(own.shape)
        mine, shares = T.directions(own, predicted)
        self.assertTrue(np.allclose(mine, spectrum(own, predicted)))
        self.assertTrue(np.allclose(shares.sum(0), 1.0))

    def test_one_part_lost(self):
        rng, own = made_up(1)
        predicted = own + 0.1 * rng.standard_normal(own.shape)
        predicted[:, 2] = 0.0  # burden is not read at all
        spectrum, shares = T.directions(own, predicted)
        self.assertLess(spectrum[-1], 0.05)
        self.assertGreater(shares[2, -1], 0.95)
        self.assertEqual(T.words(shares[:, -1], NAMES), ("mainly burden", "burden"))

    def test_a_mix_is_called_a_mix(self):
        rng, own = made_up(2)
        predicted = own + 0.1 * rng.standard_normal(own.shape)
        both = (own[:, 1] + own[:, 2]) / 2  # the code keeps ventricle + burden and drops ventricle - burden
        predicted[:, 1] = predicted[:, 2] = both
        spectrum, shares = T.directions(own, predicted)
        self.assertLess(spectrum[-1], 0.1)
        self.assertAlmostEqual(shares[1, -1], 0.5, delta=0.08)
        self.assertAlmostEqual(shares[2, -1], 0.5, delta=0.08)
        word, main = T.words(shares[:, -1], NAMES)
        if main is None:
            self.assertTrue(word.startswith("a mix") and "ventricle" in word and "burden" in word)

    def test_words(self):
        self.assertEqual(T.words(np.array([0, 0, 0.51, 0.49, 0, 0, 0.0]), NAMES), ("mainly burden", "burden"))
        word, main = T.words(np.array([0.1, 0.3, 0.4, 0.2, 0, 0, 0.0]), NAMES)
        self.assertIsNone(main)
        self.assertEqual(word, "a mix (burden, ventricle)")


class Readout(unittest.TestCase):
    def test_kernel_readout_finds_the_missing_part(self):
        rng, own = made_up(3, 400)
        kept = [0, 1, 3, 4, 5, 6]
        code = np.tanh(own[:, kept] @ rng.standard_normal((6, 8))) + 0.05 * rng.standard_normal((400, 8))
        got = T.read_view(code, own)
        self.assertLess(got["last"], 0.2)
        self.assertGreater(got["lost_shares"][2], 0.8)
        self.assertEqual(got["below"], 1)
        self.assertLess(got["r2"][2], 0.2)
        self.assertGreater(min(got["r2"][i] for i in kept), 0.6)


class Codes(unittest.TestCase):
    def test_code_list(self):
        todo = T.codes()
        self.assertEqual(len(todo), 124)
        self.assertEqual(sum(g == "n20k" for g, _, _ in todo.values()), 10)
        self.assertTrue(set(g for g, _, _ in todo.values()) == set(T.REFERENCE))
        self.assertTrue(all((T.ROOT / path).exists() for _, path, _ in todo.values()))
        primary = [r for g, _, r in todo.values() if g in T.PRIMARY and not r["holds_kernel"]]
        self.assertEqual(len(primary), 16)


if __name__ == "__main__":
    unittest.main()
