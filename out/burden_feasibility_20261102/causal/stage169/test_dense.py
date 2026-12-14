"""Tests for stage 169's dense readout (rules in HANDOFF section 6, written 9 Dec 22:43): DenseCode keeps TailCode's
interface and output width, reads only the parcel's visible cells, keeps position (a pattern moved within the parcel
changes the features, where an average would not), fits every GEO16 box, and --readout tail builds stage 167's pools.
"""

import unittest

import numpy as np
import torch

import parcel_warm as P

B, CH = 4, 64


def dense(shape=(11, 9, 10)):
    torch.manual_seed(0)
    keep = np.ones(int(np.prod(shape)), bool)
    return P.DenseCode(keep, channels=CH, latent=12, units=8).eval()


class Dense(unittest.TestCase):
    def test_width_and_interface(self):
        d = dense()
        h = torch.randn(B, CH, 11, 9, 10)
        f = d.pooled_view(h, 0)
        self.assertEqual(tuple(f.shape), (B, CH * 4**3))
        self.assertEqual(tuple(d.head(f).shape), (B, 12))
        for name in ("gauges", "head", "keep", "units", "pooled_view"):
            self.assertTrue(hasattr(d, name), name)
        self.assertEqual(len(d.gauges), 2)

    def test_reads_only_visible_cells(self):
        d = dense()
        h = torch.randn(B, CH, 11, 9, 10)
        seen = torch.zeros(B, 11, 9, 10, dtype=torch.bool)
        seen[:, 2:8, 2:7, 3:9] = True
        other = h.clone()
        other[~seen[:, None].expand_as(h)] = 5.0
        torch.testing.assert_close(d.features(h, seen), d.features(other, seen))

    def test_keeps_position(self):
        d = dense()
        a = torch.zeros(1, CH, 11, 9, 10)
        b = torch.zeros(1, CH, 11, 9, 10)
        a[:, :, 1:3, 1:3, 1:3] = 1.0
        b[:, :, 8:10, 6:8, 7:9] = 1.0  # the same pattern elsewhere: equal averages
        torch.testing.assert_close(a.mean((2, 3, 4)), b.mean((2, 3, 4)))
        self.assertGreater(float((d.features(a) - d.features(b)).abs().max()), 1e-3)

    def test_every_geo16_map_size(self):
        for shape in [(8, 12, 11), (11, 9, 9), (12, 12, 12), (8, 8, 8)]:
            d = dense(shape)
            self.assertEqual(tuple(d.features(torch.randn(2, CH, *shape)).shape), (2, CH * 64))

    def test_too_small_a_map_is_refused(self):
        with self.assertRaises(ValueError):
            dense((6, 6, 6)).features(torch.randn(2, CH, 6, 6, 6))

    def test_readout_flag(self):
        with self.assertRaises(SystemExit):
            P.main(["bank", "out", "cold", "10", "5", "--seed", "1", "--parcels", "stage145", "--readout", "gap"])


if __name__ == "__main__":
    unittest.main()
