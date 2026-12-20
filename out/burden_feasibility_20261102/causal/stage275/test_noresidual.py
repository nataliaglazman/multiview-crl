"""Tests for stage 275's --no-residual (rules in causal/stage275/NOTES.md): without the flag the banks are stage 171's
exactly; with it the scan channel is unchanged, the residual channel is zeros and the residual files are never read."""

import unittest
from pathlib import Path

import numpy as np

import parcel_warm as P

BANK = str(Path(__file__).resolve().parents[2] / "bank_causal_nofield_fixedpos")
ROWS = np.array([7, 0, 3, 1999])


class NoResidual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.warm = P.C.load_warm()
        cls.ref = cls.warm.Bank(BANK, "train", "t1_04", None, True).images(ROWS, "cpu")

    def test_without_the_flag_the_bank_is_stage_171s(self):
        got = P.open_bank(self.warm, BANK, "train", "t1_04").images(ROWS, "cpu")
        self.assertTrue(np.array_equal(got.numpy(), self.ref.numpy()))

    def test_with_the_flag_the_residual_channel_is_zero(self):
        bank = P.open_bank(self.warm, BANK, "train", "t1_04", no_residual=True)
        self.assertFalse(any(isinstance(r, np.memmap) for r in bank.residuals))
        got = bank.images(ROWS, "cpu").numpy()
        self.assertEqual(got.shape, self.ref.shape)
        self.assertTrue(np.array_equal(got[:, 0], self.ref.numpy()[:, 0]))
        self.assertEqual(float(np.abs(got[:, 1]).max()), 0.0)
        self.assertGreater(float(np.abs(self.ref.numpy()[:, 1]).max()), 0.0)

    def test_test_split_and_count(self):
        bank = P.open_bank(self.warm, BANK, "test", "t1_04", 1000, no_residual=True)
        self.assertEqual(len(bank), 1000)
        self.assertEqual(bank.images(np.array([5]), "cpu").shape[1], 2)

    def test_the_flag_parses_and_is_recorded(self):
        src = Path(P.__file__).read_text()
        self.assertIn('"no_residual": bool(a.no_residual)', src)
        self.assertIn('no_residual = bool(report.get("no_residual"))', src)
        self.assertEqual(src.count("open_bank(warm, a.bank"), 5)


if __name__ == "__main__":
    unittest.main()
