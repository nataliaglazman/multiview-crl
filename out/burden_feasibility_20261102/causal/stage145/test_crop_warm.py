"""Tests for stage 145's crop trainer: the frozen masks are stage 137's, each padded box holds its crop under the
recipe's largest jitter, the backbone's map matches the box's cells, each block reads only its crop, the jittered cut
slices its channels right, and the loss reaches every crop's pool and both backbones."""

import itertools
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import crop_warm as C

sys.path.insert(0, str(Path(C.__file__).resolve().parent.parent / "stage137"))
import crop_gate as G  # noqa: E402


def rigid(degrees, shifts, size=64):
    """warm.jitter's transform for given angles about x, y, z (degrees) and shifts (voxels), as a (1, 3, 4) theta."""
    a, b, c = np.deg2rad(degrees)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    theta = np.zeros((1, 3, 4))
    theta[0, :, :3] = rz @ ry @ rx
    theta[0, :, 3] = np.asarray(shifts, float) * 2 / size
    return torch.as_tensor(theta, dtype=torch.float32)


def moved(x, theta):
    grid = F.affine_grid(theta.expand(len(x), 3, 4), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


class MaskTests(unittest.TestCase):
    def test_masks_are_stage_137s(self):
        masks, ref = C.crop_masks(), G.masks(revision=1)
        for c in C.CROPS:
            np.testing.assert_array_equal(masks[c], ref[c])

    def test_boxes_hold_the_jittered_crops(self):
        masks = C.crop_masks()
        box = C.boxes(masks)
        for c in C.CROPS:
            self.assertTrue(all(lo % C.STRIDE == 0 and hi % C.STRIDE == 0 for lo, hi in box[c]))
            m = torch.from_numpy(masks[c].astype(np.float32))[None, None]
            outside = torch.ones_like(m)
            outside[(0, 0) + C.box_slices(box[c])] = 0
            for signs in itertools.product((-1, 1), repeat=6):
                theta = rigid(np.array(signs[:3]) * 3.0, np.array(signs[3:]) * 2.0)
                self.assertLess(float((moved(m, theta) * outside).sum()), 1e-6, (c, signs))

    def test_every_crop_has_visible_and_interior_cells(self):
        warm = C.load_warm()
        masks = C.crop_masks()
        box = C.boxes(masks)
        interior = warm.interior_cells(str(G.BANK))
        for c, m in zip(C.CROPS, C.mask_tensors(masks, "cpu")):
            seen = C.visible(m[(slice(None), slice(None)) + C.box_slices(box[c])])[0].flatten().numpy()
            keep = C.box_keep(interior, box[c])
            self.assertGreater(int(seen.sum()), 0, c)
            self.assertGreater(int((seen & keep).sum()), 0, c)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.warm = C.load_warm()
        cls.args, cls.model, cls.pools, cls.box = C.build(cls.warm, 81, 8, "t1_04", str(G.BANK), "cpu")
        cls.masks_t = C.mask_tensors(C.crop_masks(), "cpu")

    def test_recipe_settings(self):
        self.assertEqual(self.warm.RECIPE_SHA, C.WARM_SHA)
        self.assertEqual((self.args.batch_size, self.args.tau, self.args.lr, self.args.grad_clip), (32, 0.1, 1e-4, 2.0))
        self.assertEqual((self.args.seed, self.args.loader_seed, self.args.content_channels), (81, 10081, 8))
        self.assertTrue(self.args.standardize_code and self.args.cross_view_negs_only)
        self.assertEqual(self.model.encoder.layers[0][0].in_channels, 2)
        self.assertEqual({c: p.head[-1].out_features for c, p in self.pools.items()}, {c: 12 for c in C.CROPS})

    def test_map_matches_the_box_cells(self):
        with torch.no_grad():
            for c in C.CROPS:
                shape = [hi - lo for lo, hi in self.box[c]]
                h = self.model._encode(torch.zeros(2, 2, *shape), 2, None)
                self.assertEqual(list(h.shape[2:]), [s // C.STRIDE for s in shape], c)
                self.assertEqual(int(np.prod(h.shape[2:])), len(self.pools[c].keep), c)

    def test_each_block_reads_only_its_crop(self):
        torch.manual_seed(0)
        x = torch.rand(4, 2, 64, 64, 64)
        self.model.eval()
        self.pools.eval()
        with torch.no_grad():
            base = C.blocks(self.model, self.pools, C.cut(x, self.masks_t, self.box))
            for c, m in zip(C.CROPS, self.masks_t):
                noisy = C.blocks(self.model, self.pools, C.cut(x + (1 - m) * torch.rand_like(x), self.masks_t, self.box))
                torch.testing.assert_close(noisy[c], base[c])
                inside = C.blocks(self.model, self.pools, C.cut(x + m * torch.rand_like(x), self.masks_t, self.box))
                self.assertGreater(float((inside[c] - base[c]).abs().max()), 1e-6, c)

    def test_jittered_cut_slices_its_channels(self):
        torch.manual_seed(1)
        x = torch.rand(4, 2, 64, 64, 64)
        identity = types.SimpleNamespace(jitter=lambda s, shift, degrees, rng: moved(s, rigid([0, 0, 0], [0, 0, 0])))
        direct = C.cut(x, self.masks_t, self.box)
        stacked = C.cut(x, self.masks_t, self.box, identity, 1.0, 1.0, None)
        for c in C.CROPS:
            torch.testing.assert_close(stacked[c][0], direct[c][0], atol=1e-5, rtol=0)
            self.assertTrue(torch.equal(stacked[c][1], direct[c][1]), c)

    def test_loss_reaches_every_pool_and_both_backbones(self):
        import training.main_conv_synthetic as T

        torch.manual_seed(2)
        x = torch.rand(8, 2, 64, 64, 64)
        self.model.train()
        self.pools.train()
        out = C.blocks(self.model, self.pools,
                       C.cut(x, self.masks_t, self.box, self.warm, 2.0, 3.0, np.random.default_rng(0)))
        sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
        loss = sum(T.contrastive_loss(out[c], self.model, self.args, sim, crit, None) for c in C.CROPS) / 4
        self.model.zero_grad()
        self.pools.zero_grad()
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        for c in C.CROPS:
            self.assertGreater(float(self.pools[c].head[0].weight.grad.abs().sum()), 0, c)
        for encoder in (self.model.encoder, self.model.encoder_v1):
            self.assertGreater(float(encoder.layers[0][0].weight.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
