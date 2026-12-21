"""Stage 279: the bank builder and the positive control's readout.

    python -m unittest causal/stage279/test_build279.py     (from out/burden_feasibility_20261102; about two minutes)
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build279 as B279  # noqa: E402
import readable as R  # noqa: E402

LIMIT = 3


class Builder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="s279_"))
        cls.same = B279.build(cls.tmp / "same", {}, None, 0.4, workers=3, limit=LIMIT)
        cls.weak = B279.build(cls.tmp / "weak", {"sulcal": 0.05}, None, 0.4, workers=3, limit=LIMIT)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_no_change_is_the_main_bank(self):
        for split in ("train", "val", "test"):
            for key in ("t1_04", "flair", "zc", "vox", "cells"):
                new = np.load(self.tmp / "same" / f"{split}_{key}.npy", mmap_mode="r")[:LIMIT]
                old = np.load(B279.MAIN / f"{split}_{key}.npy", mmap_mode="r")[:LIMIT]
                self.assertTrue(np.array_equal(new, old), f"{split}_{key}")
        self.assertEqual(self.same["redrawn_against_main_bank"], {s: [0, LIMIT] for s in ("train", "val", "test")})
        self.assertTrue(np.array_equal(np.load(self.tmp / "same" / "causal_adj.npy"), np.load(B279.MAIN / "causal_adj.npy")))

    def test_an_amplitude_changes_the_scans_and_not_the_latents(self):
        self.assertEqual(self.weak["amp_scale"], [1, 1, 1, 1, 1, 1, 1, 1, 0.05])
        self.assertEqual(self.weak["redrawn_against_main_bank"]["test"], [0, LIMIT])
        new = np.load(self.tmp / "weak" / "test_flair.npy", mmap_mode="r")[:LIMIT].astype(np.float32)
        old = np.load(B279.MAIN / "test_flair.npy", mmap_mode="r")[:LIMIT].astype(np.float32)
        self.assertGreater(np.abs(new - old).max(), 0.05)
        self.assertTrue(np.array_equal(np.load(self.tmp / "weak" / "test_vox.npy")[:LIMIT],
                                       np.load(B279.MAIN / "test_vox.npy")[:LIMIT]))  # the lesion is untouched

    def test_refuses_an_existing_folder_and_bad_amps(self):
        with self.assertRaises(FileExistsError):
            B279.build(self.tmp / "same", {}, None, 0.4, workers=1, limit=1)

        def error(message):
            raise ValueError(message)

        self.assertEqual(B279.parse_amps(["ventricle=0.175"], error), {"ventricle": 0.175})
        for bad in (["tumour=2"], ["sulcal"], ["sulcal=0"]):
            with self.assertRaises(ValueError):
                B279.parse_amps(bad, error)


class Readout(unittest.TestCase):
    def test_dual_ridge_reads_a_weak_linear_part_and_not_noise(self):
        rng = np.random.default_rng(0)
        n, m, voxels = 300, 150, 2000
        latent = rng.standard_normal((n + m, 2))
        strong = rng.standard_normal(voxels) * 5
        weak = np.zeros(voxels)
        weak[:20] = 0.5  # a small effect on twenty voxels
        scans = latent[:, :1] * strong + latent[:, 1:2] * weak + 0.05 * rng.standard_normal((n + m, voxels))
        centred = scans - scans[:n].mean(0)
        k_train, k_test = centred[:n] @ centred[:n].T, centred[n:] @ centred[:n].T
        targets = np.c_[latent, rng.standard_normal(n + m)]
        r2, _ = R.read(k_train, k_test, targets[:n], targets[n:])
        self.assertGreater(r2[0], 0.95)
        self.assertGreater(r2[1], 0.8)
        self.assertLess(r2[2], 0.1)

    def test_kernels_match_the_plain_product(self):
        tmp = Path(tempfile.mkdtemp(prefix="s279k_"))
        try:
            rng = np.random.default_rng(1)
            for split, n in (("train", 7), ("test", 4)):
                np.save(tmp / f"{split}_flair.npy", rng.standard_normal((n, 40, 3, 3)).astype(np.float16))
            k_train, k_test = R.kernels(tmp, "flair")
            a = np.load(tmp / "train_flair.npy").astype(np.float32).reshape(7, -1)
            b = np.load(tmp / "test_flair.npy").astype(np.float32).reshape(4, -1)
            self.assertTrue(np.allclose(k_train, (a - a.mean(0)) @ (a - a.mean(0)).T, atol=1e-3))
            self.assertTrue(np.allclose(k_test, (b - a.mean(0)) @ (a - a.mean(0)).T, atol=1e-3))
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
