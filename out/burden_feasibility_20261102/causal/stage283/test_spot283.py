"""Stage 283: the second spot and the bank builder.

    python -m unittest causal/stage283/test_spot283.py     (from out/burden_feasibility_20261102; a few minutes)
"""

import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "stage278")]
import build283 as B283  # noqa: E402
import effect as E  # noqa: E402  (stage 278)
import spot as S  # noqa: E402

LIMIT = 3
SPACING = 2.0 / 63


def block(lower, upper):
    white = np.zeros((64, 64, 64), dtype=bool)
    white[tuple(slice(a, b) for a, b in zip(lower, upper))] = True
    return white


class Placement(unittest.TestCase):
    def test_both_spheres_go_nearest_their_targets_and_stay_clear(self):
        lesion, voxel = S.place(block((10, 10, 20), (54, 54, 50)), SPACING, 0.1, 0.09)
        self.assertEqual(lesion.tolist(), list(S.B.FIXED_CENTRE))
        self.assertEqual(voxel.tolist(), list(S.CENTRE))
        self.assertGreaterEqual(np.linalg.norm(voxel - lesion) * SPACING, 0.1 + 0.09 + SPACING)

    def test_the_spot_moves_away_when_its_target_is_too_near_the_lesion(self):
        white = block((10, 10, 20), (54, 54, 50))
        lesion, voxel = S.place(white, SPACING, 0.1, 0.09, centre=tuple(S.B.FIXED_CENTRE))
        self.assertGreaterEqual(np.linalg.norm(voxel - lesion) * SPACING, 0.1 + 0.09 + SPACING - 1e-9)
        self.assertLess(np.linalg.norm(voxel - lesion), 8)

    def test_no_room_is_an_error_that_does_not_redraw(self):
        from eval.synthetic.synthetic_dataset import LesionPlacementError

        with self.assertRaises(S.SpotPlacementError):
            S.place(block((24, 18, 33), (33, 27, 42)), SPACING, 0.1, 0.09)  # room for the lesion alone
        self.assertFalse(issubclass(S.SpotPlacementError, LesionPlacementError))


class Fake:
    """The parts of the renderer the spot touches, with a fixed anatomy and no lesion."""

    res, lesion_radius = 64, 0.1

    def __init__(self, white):
        import torch

        grid = torch.linspace(-1, 1, 64)
        self.coords = torch.stack(torch.meshgrid(grid, grid, grid, indexing="ij"), -1)
        self.tissue = torch.where(torch.from_numpy(white), 2, 1)
        self.zeros = torch.zeros(64, 64, 64)

    def render_structure(self, z_content, *a, **k):
        return self.tissue, self.zeros

    def render_modality(self, tissue_map, lesion_load, *a, **k):
        return lesion_load


class Wrapping(unittest.TestCase):
    def test_the_spot_is_added_at_rendering_and_can_be_switched_off(self):
        import torch

        fake = Fake(block((10, 10, 20), (54, 54, 50)))
        state = S.install(fake, 1.0, 0.09)
        tissue, load = fake.render_structure(torch.zeros(9))
        self.assertEqual(float(load.sum()), 0.0)  # the lesion load the renderer returns stays the lesion's
        drawn = fake.render_modality(tissue, load)
        self.assertGreater(float(drawn.sum()), 20.0)
        self.assertEqual(state["voxel"].tolist(), list(S.CENTRE))
        state["off"] = True
        self.assertEqual(float(fake.render_modality(tissue, load).sum()), 0.0)
        state["off"] = False
        with self.assertRaises(RuntimeError):
            fake.render_modality(torch.ones_like(tissue), load)  # another anatomy than the spot was drawn for
        with self.assertRaises(RuntimeError):
            S.install(fake, 1.0, 0.09)  # never twice on one renderer

    def test_no_room_is_an_error_or_a_redraw_for_the_measurement_only(self):
        import torch
        from eval.synthetic.synthetic_dataset import LesionPlacementError

        small = block((24, 18, 33), (33, 27, 42))
        fake = Fake(small)
        S.install(fake, 1.0, 0.09)
        with self.assertRaises(S.SpotPlacementError):
            fake.render_structure(torch.zeros(9))
        fake = Fake(small)
        S.install(fake, 1.0, 0.09, no_room="redraw")
        with self.assertRaises(LesionPlacementError):
            fake.render_structure(torch.zeros(9))
        with self.assertRaises(ValueError):
            S.install(Fake(small), 1.0, 0.09, no_room="skip")


class OnTheRenderer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            S.configure({"gain": 1.0, "radius": 0.09})
            cls.ds, cls.move = E.dataset("test", 1000, {}, None)
            cls.item = cls.ds[0]
            cls.state = cls.ds._inner.renderer._spot283
            cls.tissue = cls.state["tissue"].clone()
            S.configure(None)
            cls.plain, _ = E.dataset("test", 1000, {}, None)
            cls.plain_item = cls.plain[0]

    def test_the_load_grows_with_the_factor_and_stays_in_white_matter(self):
        r = self.ds._inner.renderer
        sums = [float(S.spot_load(r, self.tissue, z, 1.0, 0.09)[0].sum()) for z in (-2.0, -0.5, 0.0, 0.5, 2.0)]
        self.assertEqual(sums, sorted(sums))
        self.assertGreater(sums[-1], 3 * sums[0])
        load, voxel = S.spot_load(r, self.tissue, 3.0, 1.0, 0.09)
        self.assertTrue(bool((self.tissue[load > 0] == 2).all()))
        self.assertAlmostEqual(float(load.max()), 1.0, places=5)
        flat = [float(S.spot_load(r, self.tissue, z, 0.0, 0.09)[0].sum()) for z in (-2.0, 2.0)]
        self.assertEqual(flat[0], flat[1])  # gain 0: the factor is not in the scan

    def test_only_voxels_around_the_spot_differ_from_the_plain_renderer(self):
        voxel = np.asarray(self.state["voxel"])
        for view in (0, 1):
            new, old = self.item["image"][view][0].numpy(), self.plain_item["image"][view][0].numpy()
            where = np.argwhere(new != old)
            self.assertGreater(len(where), 20)
            self.assertLess(np.linalg.norm(where - voxel, axis=1).max(), 5.5)
        self.assertEqual(self.ds._fixed_mean, self.plain._fixed_mean)
        self.assertEqual(self.ds._fixed_scale, self.plain._fixed_scale)
        self.assertTrue(np.array_equal(np.asarray(self.item["gt_latents"]["z_content"]),
                                       np.asarray(self.plain_item["gt_latents"]["z_content"])))

    def test_configure_puts_bank_back(self):
        self.assertIs(S.B.set_position, S.SET_POSITION)
        self.assertIs(S.B.T.make_dataset, S.MAKE_DATASET)
        self.assertEqual(list(S.B.CAUSAL_FACTORS.values()),
                         ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"])
        self.assertEqual(list(S.FACTORS8.values()),
                         ["brain", "ventricle", "burden", "spot", "thickness", "temporal", "lr", "sulcal"])
        self.assertIsNone(getattr(self.plain._inner.renderer, "_spot283", None))


class Builder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="s283_"))
        cls.meta = B283.build(cls.tmp / "bank", 1.0, 0.09, workers=3, limit=LIMIT)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_the_bank_is_the_main_bank_plus_the_spot(self):
        self.assertEqual(self.meta["redrawn_against_main_bank"], {s: [0, LIMIT] for s in ("train", "val", "test")})
        for split, cell in self.meta["against_main_bank"].items():
            self.assertEqual(cell["records_differ"], [], split)
            for view in B283.VIEWS:
                self.assertEqual(cell[view]["unchanged_subjects"], 0, (split, view))
                self.assertLess(cell[view]["farthest_from_centre"], 6.0, (split, view))
                self.assertGreater(cell[view]["largest_change"], 0.05, (split, view))
        self.assertEqual(self.meta["factors"][3], "spot")

    def test_refuses_an_existing_folder(self):
        with self.assertRaises(FileExistsError):
            B283.build(self.tmp / "bank", 1.0, 0.09, workers=1, limit=1)


if __name__ == "__main__":
    unittest.main()
