"""Stage 165: stand-in tests (no ADNI data, no synthetic bank).

    python -m unittest -q test_crop_readout.py
"""

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crop_readout as C  # noqa: E402


class Pinned(unittest.TestCase):
    def test_crop_gate_is_stage156s(self):
        here = hashlib.sha256((HERE / "crop_gate.py").read_bytes()).hexdigest()
        there = hashlib.sha256((HERE.parent / "stage156" / "crop_gate.py").read_bytes()).hexdigest()
        self.assertEqual(here, there)


class Pieces(unittest.TestCase):
    def test_shifts_are_reproducible_and_bounded(self):
        a, b = C.shifts(50, tag=1), C.shifts(50, tag=1)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, C.shifts(50, tag=2)))
        self.assertLessEqual(np.abs(a).max(), C.MAX_SHIFT)

    def test_own_crop_undoes_the_shift(self):
        rng = np.random.default_rng(0)
        vol = rng.standard_normal((3, 16, 16, 16)).astype(np.float32)
        mask = np.zeros((16, 16, 16), bool)
        mask[5:9, 6:10, 4:8] = True
        s = np.array([[1, -2, 0], [2, 2, -1], [0, 0, 0]])
        own = C.own_values(vol, s, mask)
        for i in range(3):
            self.assertTrue(np.allclose(own[i], vol[i][mask]))
        fixed = C.gather(vol, s, mask)
        self.assertFalse(np.allclose(fixed[0], vol[0][mask]))

    def test_components_stop_at_the_rank(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((300, 10))
        f = C.components(x, x[:20], 256)
        self.assertEqual(f.shape, (20, 10))
        self.assertTrue(np.isfinite(f).all())

    def test_summary_shape(self):
        self.assertEqual(C.summary([np.arange(100.0), np.arange(50.0)]).shape, (2, len(C.QUANTILES) + 2))

    def test_verdict(self):
        def rep(a0u, a0, a2, a3, a4, a2u, a1=0.0):
            row = {"r2": dict(A0_unshifted=a0u, A0=a0, A1=a1, A2=a2, A3=a3, A4=a4, A2_unshifted=a2u)}
            return {"own": {"V": "ventricle"}, "crops": {"V": {"T1": row, "FLAIR": row}}}
        self.assertEqual(C.verdict_s165(rep(0.9, 0.6, 0.8, 0.5, 0.8, 0.8))[0], "passes")
        self.assertEqual(C.verdict_s165(rep(0.9, 0.85, 0.9, 0.9, 0.9, 0.9))[0], "fails")  # drop too small
        self.assertEqual(C.verdict_s165(rep(0.9, 0.6, 0.65, 0.6, 0.8, 0.8))[0], "fails")  # nothing wins back
        self.assertEqual(C.verdict_s165(rep(0.9, 0.6, 0.8, 0.5, 0.7, 0.8))[0], "fails")  # own crop short


class Moved(unittest.TestCase):
    def test_gather_wrap_matches_roll(self):
        rng = np.random.default_rng(2)
        vol = rng.standard_normal((12, 12, 12)).astype(np.float32)
        coords = np.argwhere(np.ones((12, 12, 12), bool))[::7]
        s = np.array([2, -1, 3])
        rolled = C.moved(vol, s)
        self.assertTrue(np.allclose(C.gather_at(rolled, coords, s, True), vol[coords[:, 0], coords[:, 1], coords[:, 2]]))

    def test_gather_outside_is_zero(self):
        vol = np.ones((5, 5, 5), np.float32)
        self.assertEqual(C.gather_at(vol, np.array([[4, 4, 4], [2, 2, 2]]), [1, 0, 0], False).tolist(), [0.0, 1.0])

    def test_best_offset_finds_a_shift(self):
        rng = np.random.default_rng(3)
        from scipy import ndimage

        base = ndimage.gaussian_filter(rng.standard_normal((24, 24, 24)), 1.5).astype(np.float32)
        mask = np.zeros(base.shape, bool)
        mask[8:16, 8:16, 8:16] = True
        coords = np.argwhere(mask)
        template = base[mask]
        for s in ([1, -2, 0], [3, 3, -3], [0, 0, 0]):
            got = C.best_offset(C.moved(base, s), coords, template, 3, wrap=True)
            self.assertEqual(got.tolist(), s)

    def test_verdict_r1(self):
        def rep(a0u, a0, m1, m2):
            v = {"A0_unshifted": a0u, "A0": a0, "A1": 0.0, "M1": m1, "M2": m2}
            return {"own": {"V": "ventricle"}, "crops": {"V": {"views": {"T1": v, "FLAIR": v}}}}
        self.assertEqual(C.verdict_s165r(rep(0.9, 0.7, 0.88, 0.85))[:2], ("passes", True))
        self.assertEqual(C.verdict_s165r(rep(0.9, 0.7, 0.88, 0.75))[:2], ("passes", False))
        self.assertEqual(C.verdict_s165r(rep(0.9, 0.7, 0.8, 0.85))[0], "fails")


if __name__ == "__main__":
    unittest.main()
