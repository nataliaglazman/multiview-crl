"""Tests for stage 266's augmentation (augment266.py). Torch on the CPU; the residual tests read the synthetic main bank
(bank_causal_nofield_fixedpos, no ADNI data) and are skipped where it is absent.

  PYTHONPATH=out/burden_feasibility_20261102/causal/stage266 python -m unittest -q test_augment266
"""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import augment266 as A

BANK = Path(__file__).resolve().parents[2] / "bank_causal_nofield_fixedpos"
MODERATE = {"gamma": 0.3, "bias": 0.10, "blur": 0.0, "noise": 0.05}
STRONG = {"gamma": 0.5, "bias": 0.20, "blur": 1.0, "noise": 0.10}


def toy(n=4, size=24, seed=0):
    """(n, size^3) z-scored 'scans': a smooth positive pattern inside a ball, 0 outside, each row its own pattern."""
    g = torch.Generator().manual_seed(seed)
    c = torch.linspace(-1, 1, size)
    zz, yy, xx = torch.meshgrid(c, c, c, indexing="ij")
    ball = (xx**2 + yy**2 + zz**2) < 0.8
    rows = []
    for _ in range(n):
        w = torch.randn(3, generator=g)
        v = 2 + torch.sin(3 * xx * w[0]) + torch.cos(2 * yy * w[1]) + 0.5 * zz * w[2]
        v = v + 0.1 * torch.randn(v.shape, generator=g)
        rows.append(v * ball)
    x = torch.stack(rows)
    brain = x != 0
    mean, sd = A.brain_stats(x, brain)
    return (x - mean) / sd * brain, brain


def gen(seed=7):
    return torch.Generator().manual_seed(seed)


class Intensity(unittest.TestCase):
    def test_off_is_the_z_scored_input(self):
        x, brain = toy()
        out = A.intensity(x, brain, generator=gen())
        self.assertLess(float((out - x).abs().max()), 1e-5)  # z-scoring is invariant to the [0, 1] rescaling

    def test_outside_stays_zero_and_brain_is_z_scored(self):
        x, brain = toy()
        for settings in (MODERATE, STRONG):
            out = A.intensity(x, brain, generator=gen(), **settings)
            self.assertTrue(bool((out[~brain] == 0).all()))
            mean, sd = A.brain_stats(out, brain)
            self.assertLess(float(mean.abs().max()), 1e-5)
            self.assertLess(float((sd - 1).abs().max()), 1e-5)
            self.assertTrue(bool(torch.isfinite(out).all()))

    def test_each_row_its_own_draw(self):
        x, brain = toy(n=1)
        x2, b2 = x.repeat(2, 1, 1, 1), brain.repeat(2, 1, 1, 1)
        for settings in ({"gamma": 0.3}, {"bias": 0.1}, {"blur": 1.0}, {"noise": 0.05}):
            out = A.intensity(x2, b2, generator=gen(), **settings)
            self.assertGreater(float((out[0] - out[1]).abs().max()), 1e-3, settings)

    def test_gamma_keeps_order(self):
        x, brain = toy(n=2)
        out = A.intensity(x, brain, gamma=0.5, generator=gen())
        for i in range(2):
            a, b = x[i][brain[i]], out[i][brain[i]]
            self.assertTrue(bool(torch.equal(torch.argsort(a, stable=True), torch.argsort(b, stable=True))))

    def test_field_is_smooth_and_changes_the_scan(self):
        x, brain = toy(n=8)
        field = torch.randn(8, 1, A.GRID, A.GRID, A.GRID, generator=gen(3)) * 0.2
        full = torch.nn.functional.interpolate(field, size=x.shape[1:], mode="trilinear", align_corners=True)[:, 0]
        spacing = (x.shape[1] - 1) / (A.GRID - 1)  # voxels between control points
        steepest = float((field[:, 0, 1:] - field[:, 0, :-1]).abs().max()) / spacing
        self.assertLessEqual(float((full[:, 1:] - full[:, :-1]).abs().max()), steepest + 1e-6)
        out = A.intensity(x, brain, bias=0.1, generator=gen(3))
        r = [float(torch.corrcoef(torch.stack([out[i][brain[i]], x[i][brain[i]]]))[0, 1]) for i in range(8)]
        self.assertLess(max(r), 0.9999)
        self.assertGreater(min(r), 0.8)

    def test_blur_identity_at_zero_and_smooths(self):
        x, brain = toy(n=2)
        taps = A.gaussian_taps(torch.tensor([0.0, 1.0]), 3)
        self.assertEqual(taps[0].tolist(), [0, 0, 0, 1, 0, 0, 0])
        self.assertAlmostEqual(float(taps[1].sum()), 1.0, places=6)
        same = A.smooth(x, torch.zeros(2), 3)
        self.assertLess(float((same - x).abs().max()), 1e-6)
        blurred = A.smooth(x, torch.ones(2), 3)
        rough = lambda v: float(((v[:, 1:] - v[:, :-1])[brain[:, 1:] & brain[:, :-1]] ** 2).mean())
        self.assertLess(rough(blurred), rough(x))

    def test_noise_size(self):
        x, brain = toy(n=1, size=40)
        out = A.intensity(x, brain, noise=0.1, generator=gen())
        # out = z(u + e), e of SD .1 u's SD: corr(out, x) = 1 / sqrt(1 + .01)
        r = float(torch.corrcoef(torch.stack([out[brain], x[brain]]))[0, 1])
        self.assertAlmostEqual(r, 1 / np.sqrt(1.01), delta=0.002)

    def test_strong_moves_the_scan_more_than_moderate(self):
        x, brain = toy(n=16, size=32)
        def corr(settings):
            out = A.intensity(x, brain, generator=gen(), **settings)
            return np.mean([float(torch.corrcoef(torch.stack([out[i][brain[i]], x[i][brain[i]]]))[0, 1])
                            for i in range(len(x))])
        self.assertGreater(corr(MODERATE), corr(STRONG))
        self.assertGreater(corr(STRONG), 0.5)

    def test_generator_only(self):
        x, brain = toy()
        torch.manual_seed(0)
        before = torch.random.get_rng_state()
        a = A.intensity(x, brain, generator=gen(5), **STRONG)
        b = A.intensity(x, brain, generator=gen(5), **STRONG)
        self.assertTrue(bool(torch.equal(a, b)))
        self.assertTrue(bool(torch.equal(before, torch.random.get_rng_state())))


@unittest.skipUnless((BANK / "basis_t1_04.npz").exists(), "needs the synthetic main bank")
class Residuals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = A.Residual(BANK, ("t1_04", "flair"), "cpu")

    def test_clean_scans_give_back_the_stored_residuals(self):
        r = self.R.report
        self.assertTrue(r["passes"], r)
        self.assertEqual(r["mask_voxels"], np.load(BANK / "basis_t1_04.npz")["mean"].shape[0])
        # held-out rows (not those the mask and scale were read from), both views
        rel, absolute = A.TOLERANCE
        for view, key in enumerate(("t1_04", "flair")):
            scans = torch.as_tensor(np.asarray(np.load(BANK / f"val_{key}.npy", mmap_mode="r")[:8], dtype=np.float32))
            stored = torch.as_tensor(np.asarray(np.load(BANK / f"val_{key}_res.npy", mmap_mode="r")[:8], dtype=np.float32))
            got = self.R(scans, torch.full((8,), view))
            self.assertLessEqual(float(((got - stored).abs() / (rel * stored.abs() + absolute)).max()), 1.0)

    def test_a_small_stand_in_bank_reads_the_same_mask_and_scale(self):
        work = Path(tempfile.mkdtemp())
        try:
            for key in ("t1_04", "flair"):
                for suffix in ("", "_res"):
                    np.save(work / f"train_{key}{suffix}.npy",
                            np.asarray(np.load(BANK / f"train_{key}{suffix}.npy", mmap_mode="r")[:40]))
                shutil.copy(BANK / f"basis_{key}.npz", work / f"basis_{key}.npz")
            small = A.Residual(work, ("t1_04", "flair"), "cpu")
            self.assertTrue(small.report["passes"])
            self.assertTrue(bool(torch.equal(small.mask, self.R.mask)))
            for s, t in zip(small.scales, self.R.scales):
                self.assertAlmostEqual(s, t, delta=1e-4 * t)
        finally:
            shutil.rmtree(work)

    def test_a_wrong_basis_is_refused(self):
        work = Path(tempfile.mkdtemp())
        try:
            for key in ("t1_04", "flair"):
                for suffix in ("", "_res"):
                    np.save(work / f"train_{key}{suffix}.npy",
                            np.asarray(np.load(BANK / f"train_{key}{suffix}.npy", mmap_mode="r")[:16]))
                d = np.load(BANK / f"basis_{key}.npz")
                np.savez(work / f"basis_{key}.npz", mean=d["mean"][:-5], basis=d["basis"][:-5])
            with self.assertRaises(SystemExit):
                A.Residual(work, ("t1_04", "flair"), "cpu")
        finally:
            shutil.rmtree(work)

    def test_augmenter_on_a_two_view_batch(self):
        n = 3
        t1 = np.asarray(np.load(BANK / "train_t1_04.npy", mmap_mode="r")[:n], dtype=np.float32)
        fl = np.asarray(np.load(BANK / "train_flair.npy", mmap_mode="r")[:n], dtype=np.float32)
        t1r = np.asarray(np.load(BANK / "train_t1_04_res.npy", mmap_mode="r")[:n], dtype=np.float32)
        flr = np.asarray(np.load(BANK / "train_flair_res.npy", mmap_mode="r")[:n], dtype=np.float32)
        x = torch.as_tensor(np.concatenate([np.stack([t1, t1r], 1), np.stack([fl, flr], 1)]))
        aug = A.Augmenter(seed=1, device="cpu", residual=self.R, **STRONG)
        out = aug(x)
        self.assertEqual(out.shape, x.shape)
        brain = x[:, 0] != 0
        self.assertTrue(bool((out[:, 0][~brain] == 0).all()))
        views = torch.tensor([0] * n + [1] * n)
        self.assertTrue(bool(torch.equal(out[:, 1], self.R(out[:, 0], views))))  # the residual is the new scan's
        self.assertGreater(float((out[:, 1] - x[:, 1]).abs().max()), 0.1)  # and not the stored one
        self.assertTrue(bool(torch.equal(x[:, 0][brain] != 0, torch.ones_like(x[:, 0][brain], dtype=torch.bool))))
        one = aug(x[:, :1])
        self.assertEqual(one.shape[1], 1)
        with self.assertRaises(ValueError):
            A.Augmenter(seed=1, device="cpu", **STRONG)(x)

    def test_two_views_of_one_person_get_different_draws(self):
        t1 = np.asarray(np.load(BANK / "train_t1_04.npy", mmap_mode="r")[:1], dtype=np.float32)
        t1r = np.asarray(np.load(BANK / "train_t1_04_res.npy", mmap_mode="r")[:1], dtype=np.float32)
        x = torch.as_tensor(np.concatenate([np.stack([t1, t1r], 1)] * 2))  # the same image in both view slots
        out = A.Augmenter(seed=2, device="cpu", residual=self.R, **MODERATE)(x)
        self.assertGreater(float((out[0, 0] - out[1, 0]).abs().max()), 0.05)


if __name__ == "__main__":
    unittest.main()
