import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_s150 import (
    MATCHED_WIDTHS,
    calibration_readable,
    interpolate_dimension,
    matched_deltas,
    resolution_verdict,
)


class Stage150Tests(unittest.TestCase):
    def test_existing_same_width_reference_set_excludes_1024(self):
        self.assertEqual(MATCHED_WIDTHS, (16, 32, 64, 128, 512))

    def test_resolution_verdict_requires_consistent_seed_direction(self):
        self.assertEqual(resolution_verdict([1.7, 2.0, 1.8]), "higher at 2 mm")
        self.assertEqual(resolution_verdict([-1.7, -2.0, -1.8]), "lower at 2 mm")
        self.assertEqual(resolution_verdict([0.3, -0.2, 0.1]), "no material shift by rule")
        self.assertEqual(resolution_verdict([2.0, -0.1, 2.1]), "unresolved")
        self.assertEqual(resolution_verdict([1.8, 2.0]), "incomplete")
        self.assertEqual(resolution_verdict([1.8, None, 2.0]), "incomplete")

    def test_seed_pairing_keeps_corresponding_runs_together(self):
        two = {
            "42": {"twonn": 10.0},
            "1": {"twonn": 12.0},
            "2": {"twonn": 14.0},
        }
        three = {
            "42": {"twonn": 8.0},
            "1": {"twonn": 11.0},
            "2": {"twonn": 10.0},
        }
        self.assertEqual(matched_deltas(two, three), [2.0, 1.0, 4.0])

    def test_calibration_inverse_interpolates_and_flags_out_of_range(self):
        dims = (7, 10, 12, 16)
        curve = (5.0, 8.0, 10.0, 14.0)
        self.assertEqual(interpolate_dimension(dims, curve, 10.0), 12.0)
        self.assertEqual(interpolate_dimension(dims, curve, 12.0), 14.0)
        self.assertIsNone(interpolate_dimension(dims, curve, 4.0))
        self.assertIsNone(interpolate_dimension(dims, curve, 15.0))

    def test_wide_calibration_requires_readable_rise_from_dimension_16_to_20(self):
        dims = (12, 16, 20, 24)
        self.assertTrue(calibration_readable(dims, {"a": [1.0, 3.0, 4.5, 6.0]}))
        self.assertFalse(calibration_readable(dims, {"a": [1.0, 3.0, 4.49, 6.0]}))
        self.assertFalse(calibration_readable(dims, {"a": [1.0, 3.0, 5.0, 6.0], "b": [1.0, 3.0, 4.0, 6.0]}))
        self.assertFalse(calibration_readable((12, 16, 18), {"a": [1.0, 3.0, 4.0]}))


if __name__ == "__main__":
    unittest.main()
