"""Stage 305: the parcel bank against a bank masked on disk (S305_BANK and S305_BANK_g06, made-up scans), and refusals."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage301"), str(HERE.parents[1])]
import region305 as R  # noqa: E402
import warm  # noqa: E402

BANK = os.environ["S305_BANK"]
GEO = R.load_map(HERE / "geo16.npz")


class Region(unittest.TestCase):
    def test_same_scans_as_a_bank_masked_on_disk(self):
        ours_class = R.region_bank(warm.Bank, R.mask_of(GEO, "g06"))
        rng = np.random.default_rng(0)
        for device in ("cpu", "cuda"):
            for split in ("train", "val", "test"):
                ours = ours_class(BANK, split, "t1", None, False, real=True)
                disk = warm.Bank(BANK + "_g06", split, "t1", None, False, real=True)
                self.assertEqual(len(ours), len(disk))
                for rows in (rng.permutation(len(disk))[:32], np.arange(5), np.array([3, 3, 1])):
                    a, b = ours.images(rows, device), disk.images(rows, device)
                    self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
                    self.assertTrue(torch.equal(a, b))
                    self.assertGreater(float(a.abs().max()), 0)

    def test_a_smaller_n_reads_the_first_people(self):
        ours = R.region_bank(warm.Bank, R.mask_of(GEO, "g06"))(BANK, "train", "t1", 40, False, real=True)
        disk = warm.Bank(BANK + "_g06", "train", "t1", 40, False, real=True)
        self.assertEqual(len(ours), 40)
        self.assertTrue(torch.equal(ours.images(np.arange(40), "cpu"), disk.images(np.arange(40), "cpu")))

    def test_the_parcels_share_the_brain(self):
        masks = [R.mask_of(GEO, p) for p in R.PARCELS]
        self.assertTrue((sum(m.astype(int) for m in masks) == (GEO >= 0)).all())
        self.assertEqual(min(int(m.sum()) for m in masks), 16348)

    def test_gate_m_sees_a_wrong_mask_and_a_wrong_scan(self):
        mask = R.mask_of(GEO, "g06")
        good = R.region_bank(warm.Bank, mask)
        self.assertEqual(R.check(good, mask, BANK, "t1", "cpu"), 16)
        with self.assertRaises(SystemExit):
            R.check(good, R.mask_of(GEO, "g07"), BANK, "t1", "cpu")
        other = R.region_bank(warm.Bank, mask)
        other(BANK, "train", "t1", None, False, real=True).boxes("cpu")[1][0, 20, 20, 20] += 1
        with self.assertRaises(SystemExit):
            R.check(other, mask, BANK, "t1", "cpu")

    def test_refusals(self):
        for bad in ("g16", "all", "6"):
            with self.assertRaises(SystemExit):
                R.mask_of(GEO, bad)
        with self.assertRaises(SystemExit):
            R.region_bank(warm.Bank, R.mask_of(GEO, "g06"))(BANK, "train", "t1", None, True, real=True)
        with self.assertRaises(SystemExit):
            R.train("g06", HERE / "geo16.npz", [BANK, "runs/x_geo16_g07_s42", "cold", "1", "1", "--t1key", "t1"])


if __name__ == "__main__":
    unittest.main()
