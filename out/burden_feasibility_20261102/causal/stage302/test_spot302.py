"""Stage 302: the linked spot and the bank builder.

    python -m unittest causal/stage302/test_spot302.py     (from out/burden_feasibility_20261102; a few minutes)
"""

import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage278")]
import build302 as B302  # noqa: E402
import effect as E  # noqa: E402  (stage 278)
import spot302 as S2  # noqa: E402

S = S2.S
LIMIT = 4
MAIN = B302.B283.MAIN


class Constants(unittest.TestCase):
    def test_the_value_has_unit_variance_and_the_link(self):
        self.assertAlmostEqual(S2.LINK**2 + S2.OWN**2, 1.0)
        zc = np.zeros((2, 9))
        zc[0, S2.PARENT], zc[1, S2.DIM] = 2.0, -1.0
        self.assertTrue(np.allclose(S2.value(zc), [1.2, -0.8]))

    def test_on_the_main_bank_the_value_is_linked_and_its_own_part_is_free(self):
        zc = np.load(MAIN / "train_zc.npy").astype(np.float64)
        value, own = S2.value(zc), zc[:, S2.DIM]
        self.assertLess(abs(value.std() - 1.0), 0.03)
        self.assertLess(abs(np.corrcoef(value, zc[:, S2.PARENT])[0, 1] - S2.LINK), 0.03)
        for column in S.FACTORS7:
            self.assertLess(abs(np.corrcoef(own, zc[:, column])[0, 1]), 0.05, column)

    def test_the_boxes(self):
        cube, crop = S2.box_mask(S2.CUBE), S2.box_mask(S2.CROP)
        self.assertEqual((int(cube.sum()), int(crop.sum())), (17**3, 11**3))
        self.assertTrue(bool((cube | ~crop).all()))  # the crop lies inside the cube
        for place in S2.PLACES:
            self.assertTrue(bool(crop[place]))
            self.assertGreaterEqual(min(min(p - lo, hi - p) for p, (lo, hi) in zip(place, S2.CUBE)), 7)
            self.assertGreaterEqual(min(min(p - lo, hi - p) for p, (lo, hi) in zip(place, S2.CROP)), 4)


class OnTheRenderer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            S2.configure({"gain": 0.4})
            cls.ds, _ = E.dataset("test", 1000, {}, None)
            cls.item = cls.ds[0]
            cls.state = dict(cls.ds._inner.renderer._spot283)
            cls.tissue = cls.state["tissue"].clone()
            S2.configure(None)
            cls.plain, _ = E.dataset("test", 1000, {}, None)
            cls.plain_item = cls.plain[0]

    def test_the_spot_is_drawn_from_the_value_at_its_place(self):
        zc = np.asarray(self.item["gt_latents"]["z_content"], dtype=np.float64)[:9]
        self.assertAlmostEqual(self.state["value"], float(S2.value(zc)), places=5)
        self.assertIn(tuple(int(v) for v in self.state["voxel"]), S2.PLACES)

    def test_the_load_grows_with_the_value_and_stays_in_white_matter(self):
        r = self.ds._inner.renderer
        sums = [float(S.spot_load(r, self.tissue, z, 0.4, S2.RADIUS, S2.CENTRE)[0].sum()) for z in (-2.0, -0.5, 0.0, 0.5, 2.0)]
        self.assertEqual(sums, sorted(sums))
        self.assertGreater(sums[-1], 1.5 * sums[0])
        load, _ = S.spot_load(r, self.tissue, 3.0, 0.4, S2.RADIUS, S2.CENTRE)
        self.assertTrue(bool((self.tissue[load > 0] == 2).all()))

    def test_only_voxels_inside_the_cube_differ_from_the_plain_renderer(self):
        cube = S2.box_mask(S2.CUBE)
        voxel = np.asarray(self.state["voxel"])
        for view in (0, 1):
            new, old = self.item["image"][view][0].numpy(), self.plain_item["image"][view][0].numpy()
            changed = new != old
            self.assertGreater(int(changed.sum()), 10)
            self.assertFalse(bool((changed & ~cube).any()))
            self.assertLess(np.linalg.norm(np.argwhere(changed) - voxel, axis=1).max(), 4.5)
        self.assertEqual(self.ds._fixed_mean, self.plain._fixed_mean)
        self.assertEqual(self.ds._fixed_scale, self.plain._fixed_scale)
        self.assertTrue(np.array_equal(np.asarray(self.item["gt_latents"]["z_content"]),
                                       np.asarray(self.plain_item["gt_latents"]["z_content"])))

    def test_configure_puts_bank_back(self):
        self.assertIs(S.B.set_position, S.SET_POSITION)
        self.assertIs(S.B.T.make_dataset, S.MAKE_DATASET)
        self.assertEqual(len(S.B.CAUSAL_FACTORS), 7)
        self.assertIsNone(getattr(self.plain._inner.renderer, "_spot283", None))


class Builder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="s302_"))
        cls.meta = B302.build(cls.tmp / "bank", 0.4, workers=2, limit=LIMIT)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_the_bank_is_the_main_bank_plus_the_spot(self):
        self.assertEqual(self.meta["redrawn_against_main_bank"], {s: [0, LIMIT] for s in ("train", "val", "test")})
        for split, cell in self.meta["against_main_bank"].items():
            self.assertEqual(cell["records_differ"], [], split)
            for view in ("t1_04", "flair"):
                self.assertEqual(cell[view]["unchanged_subjects"], 0, (split, view))
                self.assertLess(cell[view]["farthest_from_centre"], 4.5, (split, view))
        self.assertEqual(self.meta["factors"][3], "spot")
        self.assertEqual(self.meta["spot"]["link"], 0.6)

    def test_the_stored_graph_is_the_main_banks(self):
        self.assertTrue(np.array_equal(np.load(self.tmp / "bank" / "causal_adj.npy"), np.load(MAIN / "causal_adj.npy")))


if __name__ == "__main__":
    unittest.main()
