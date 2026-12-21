"""Stage 278, part B: the image-effect measure on the real renderer (three test subjects; about a minute).

    python -m unittest causal/stage278/test_effect.py     (from out/burden_feasibility_20261102)
"""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effect as E  # noqa: E402

ONES = {name: 1.0 for name in E.FACTORS}
PARTS = ("burden", "sulcal")


class Effect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = E.chunk((0, 3, ONES, None, True, PARTS, 0.4))
        cls.weak = E.chunk((0, 3, {**ONES, "sulcal": 0.05}, None, True, PARTS, 0.4))

    def test_amp_scale(self):
        self.assertEqual(E.amp_scale({"sulcal": 0.05, "ventricle": 0.5}), [1, 0.5, 1, 1, 1, 1, 1, 1, 0.05])
        self.assertEqual(E.OWN_SD["brain"], 1.0)
        self.assertEqual(E.OWN_SD["burden"], 0.4)

    def test_a_zero_move_changes_nothing(self):
        self.assertEqual(self.main[0]["zero"], 0.0)

    def test_every_part_changes_both_views(self):
        for row in self.main:
            for part in PARTS:
                self.assertIsNotNone(row[part])
                for view in E.VIEWS:
                    self.assertGreater(row[part][view]["E"], 0)
                    self.assertGreater(row[part][view]["N"], 1)

    def test_a_smaller_amplitude_gives_a_smaller_effect_on_that_part_only(self):
        for main, weak in zip(self.main, self.weak):
            self.assertLess(weak["sulcal"]["T1"]["E"], main["sulcal"]["T1"]["E"] / 5)
            self.assertAlmostEqual(weak["burden"]["T1"]["E"] / main["burden"]["T1"]["E"], 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
