"""Tests for stage 166's parcel trainer: GEO16's masks are stage 151's 16 geometric parcels in step A's order; each
padded box holds its parcel under the largest jitter, on the synthetic 64^3 grid and on a 96^3 grid at ADNI's jitter;
on stage 145's crops the cut and the model are crop_warm.py's exactly; cutting and back-propagating in groups changes
neither the images nor the gradient; each block reads only its parcel; the held-out shifts are stage 165's."""

import itertools
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

import parcel_warm as P

sys.path.insert(0, str(Path(P.__file__).resolve().parent.parent / "stage145"))
import crop_warm as C  # noqa: E402
import test_crop_warm as TC  # noqa: E402

STAGE151 = Path(P.__file__).resolve().parent.parent / "stage151"
GEO = STAGE151 / "parcels.npz"
BANK = str(Path(C.__file__).resolve().parents[2] / "bank_causal_nofield_fixedpos")


def held(masks, names, box, size, shift, degrees, signs):
    """Largest mass of any jittered parcel outside its box, over the given sign patterns."""
    worst = 0.0
    for c in names:
        m = torch.zeros(1, 1, size, size, size)
        m[0, 0] = torch.from_numpy(masks[c].astype(np.float32))
        outside = torch.ones_like(m)
        outside[(0, 0) + C.box_slices(box[c])] = 0
        for s in signs:
            theta = TC.rigid(np.array(s[:3]) * degrees, np.array(s[3:]) * shift, size)
            worst = max(worst, float((TC.moved(m, theta) * outside).sum()))
    return worst


class MaskTests(unittest.TestCase):
    def test_geo16_is_stage_151s_geometric_set(self):
        self.assertTrue(C.sha256(GEO).startswith("51c60fb3"))
        names, masks = P.parcel_masks(GEO, "geometric")
        regions = json.loads((STAGE151 / "geometric" / "step_a.json").read_text())["regions"]
        self.assertEqual(names, list(regions))
        sizes = [int(masks[c].sum()) for c in names]
        self.assertEqual((min(sizes), max(sizes)), (5018, 5889))
        self.assertEqual(int(sum(masks[c] for c in names).max()), 1)

    def test_stage145_setting_is_its_crops(self):
        names, masks = P.parcel_masks(P.STAGE145)
        self.assertEqual(names, list(C.CROPS))
        for c in names:
            np.testing.assert_array_equal(masks[c], C.crop_masks()[c])

    def test_margins(self):
        self.assertEqual(P.margin_for(64, 2.0, 3.0), C.MARGIN)
        self.assertGreater(P.margin_for(96, 3.0, 3.0), C.MARGIN)

    def test_boxes_hold_jittered_geo16(self):
        names, masks = P.parcel_masks(GEO, "geometric")
        box = C.boxes(masks, P.margin_for(64, 2.0, 3.0))
        signs = list(itertools.product((-1, 1), repeat=6))
        self.assertLess(held(masks, names, box, 64, 2.0, 3.0, signs), 1e-6)

    def test_boxes_hold_jittered_parcels_on_a_96_grid(self):
        names, small = P.parcel_masks(GEO, "geometric")
        masks = {c: np.pad(small[c], 16) for c in names}
        margin = P.margin_for(96, 3.0, 3.0)
        box = C.boxes(masks, margin)
        signs = list(itertools.product((-1, 1), repeat=6))[::4]
        self.assertLess(held(masks, names, box, 96, 3.0, 3.0, signs), 1e-6)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.warm = C.load_warm()
        cls.names, cls.masks = P.parcel_masks(GEO, "geometric")
        cls.args, cls.model, cls.pools, cls.box = P.build(cls.warm, 166, 8, "t1_04", BANK, "cpu", cls.names, cls.masks,
                                                          8)
        cls.masks_t = P.mask_tensors(cls.names, cls.masks, "cpu")

    def test_stage145_build_is_crop_warms(self):
        names, masks = P.parcel_masks(P.STAGE145)
        _, model, pools, box = P.build(self.warm, 81, 8, "t1_04", BANK, "cpu", names, masks, C.MARGIN)
        _, ref_model, ref_pools, ref_box = C.build(self.warm, 81, 8, "t1_04", BANK, "cpu")
        self.assertEqual(box, ref_box)
        for mine, ref in ((model, ref_model), (pools, ref_pools)):
            a, b = mine.state_dict(), ref.state_dict()
            self.assertEqual(list(a), list(b))
            for k in a:
                self.assertTrue(torch.equal(a[k], b[k]), k)

    def test_stage145_cut_is_crop_warms(self):
        names, masks = P.parcel_masks(P.STAGE145)
        box = C.boxes(masks)
        masks_t = P.mask_tensors(names, masks, "cpu")
        torch.manual_seed(3)
        x = torch.rand(4, 2, 64, 64, 64)
        plain, ref_plain = P.cut(x, names, masks_t, box), C.cut(x, masks_t, box)
        moved = P.cut(x, names, masks_t, box, self.warm, 2.0, 3.0, np.random.default_rng(5))
        ref_moved = C.cut(x, masks_t, box, self.warm, 2.0, 3.0, np.random.default_rng(5))
        for c in names:
            for mine, ref in ((plain, ref_plain), (moved, ref_moved)):
                self.assertTrue(torch.equal(mine[c][0], ref[c][0]), c)
                self.assertTrue(torch.equal(mine[c][1], ref[c][1]), c)

    def test_grouped_cut_draws_one_transform_per_row(self):
        torch.manual_seed(4)
        x = torch.rand(4, 2, 64, 64, 64)
        one, rng_one = np.random.default_rng(7), None
        whole = P.cut(x, self.names, self.masks_t, self.box, self.warm, 2.0, 3.0, one)
        rng_one = one.bit_generator.state
        parts = np.random.default_rng(7)
        grouped = P.cut(x, self.names, self.masks_t, self.box, self.warm, 2.0, 3.0, parts, group=5)
        self.assertEqual(parts.bit_generator.state, rng_one)
        for c in self.names:
            torch.testing.assert_close(grouped[c][0], whole[c][0], atol=1e-6, rtol=0)
            self.assertTrue(torch.equal(grouped[c][1], whole[c][1]), c)

    def test_grouped_backward_gives_the_same_gradient(self):
        import training.main_conv_synthetic as T

        names, masks = P.parcel_masks(P.STAGE145)
        masks_t = P.mask_tensors(names, masks, "cpu")
        torch.manual_seed(5)
        x = torch.rand(8, 2, 64, 64, 64)
        grads = []
        for group in (None, 1):
            args, model, pools, box = P.build(self.warm, 81, 8, "t1_04", BANK, "cpu", names, masks, C.MARGIN)
            model.train()
            pools.train()
            crops = P.cut(x, names, masks_t, box, self.warm, 2.0, 3.0, np.random.default_rng(0), group)
            sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
            for part in [names[g : g + (group or 4)] for g in range(0, 4, group or 4)]:
                out = C.blocks(model, pools, {c: crops[c] for c in part})
                loss = sum(T.contrastive_loss(out[c], model, args, sim, crit, None) for c in part) / len(names)
                loss.backward()
            grads.append([p.grad.clone() for p in list(model.parameters()) + list(pools.parameters()) if p.grad is not None])
        self.assertEqual(len(grads[0]), len(grads[1]))
        for a, b in zip(*grads):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)

    def test_each_block_reads_only_its_parcel(self):
        torch.manual_seed(0)
        x = torch.rand(4, 2, 64, 64, 64)
        self.model.eval()
        self.pools.eval()
        with torch.no_grad():
            base = C.blocks(self.model, self.pools, P.cut(x, self.names, self.masks_t, self.box))
            for i in (0, 7, 15):
                c, m = self.names[i], self.masks_t[i]
                noisy = C.blocks(self.model, self.pools,
                                 P.cut(x + (1 - m) * torch.rand_like(x), self.names, self.masks_t, self.box))
                torch.testing.assert_close(noisy[c], base[c])
                inside = C.blocks(self.model, self.pools,
                                  P.cut(x + m * torch.rand_like(x), self.names, self.masks_t, self.box))
                self.assertGreater(float((inside[c] - base[c]).abs().max()), 1e-6, c)

    def test_every_parcel_has_visible_interior_cells(self):
        for c, m in zip(self.names, self.masks_t):
            seen = C.visible(m[(slice(None), slice(None)) + C.box_slices(self.box[c])])[0].flatten().numpy()
            self.assertGreater(int((seen & torch.as_tensor(self.pools[c].keep).cpu().numpy().astype(bool)).sum()), 0, c)


class ShiftTests(unittest.TestCase):
    def test_held_out_shifts_are_stage_165s(self):
        sys.path.insert(0, str(Path(P.__file__).resolve().parent.parent / "stage165"))
        import crop_readout as R

        np.testing.assert_array_equal(P.held_out_shifts(1000, 2), R.shifts(1000, tag=2))

    def test_roll_rows_moves_both_views_alike(self):
        x = torch.rand(6, 2, 8, 8, 8)
        shifts = np.array([[1, 0, -2], [0, 0, 0], [-1, 2, 1]])
        out = P.roll_rows(x, shifts)
        for i, s in enumerate(shifts):
            for row in (i, i + 3):
                ref = np.roll(x[row].numpy(), tuple(s), axis=(1, 2, 3))
                np.testing.assert_array_equal(out[row].numpy(), ref)


if __name__ == "__main__":
    unittest.main()
