"""Tests for stage 171's untied backbones (rules in HANDOFF section 6, written 9 Dec 23:06): every parcel's copy starts
as the shared model and gives the shared model's blocks; a step on one parcel's loss moves only that parcel's copy;
the shared model still goes through crop_warm.blocks; the flag parses.
"""

import unittest

import torch

import parcel_warm as P


class Net(torch.nn.Module):
    """A stand-in for the recipe's model: _encode maps (2B, 3, d, h, w) to a (2B, 64, d/4, h/4, w/4) map."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(3, 64, 4, stride=4)

    def _encode(self, x, level, _):
        return self.conv(x)

    def project(self, x):
        return x


class Pool(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(64, 12)

    def pooled_view(self, h, view, visible=None):
        return h.mean((2, 3, 4))


NAMES = ["g00", "g01", "g02"]


def crops(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {c: (torch.randn(4, 3, 16, 16, 16, generator=g), torch.ones(4, 4, 4, 4, dtype=torch.bool)) for c in NAMES}


class Untied(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.shared = Net()
        self.pools = torch.nn.ModuleDict({c: Pool() for c in NAMES})

    def test_copies_start_equal_and_give_the_shared_blocks(self):
        untied = P.Untied(self.shared, NAMES)
        for c in NAMES:
            for a, b in zip(untied.nets[c].parameters(), self.shared.parameters()):
                self.assertTrue(torch.equal(a, b))
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
        x = crops()
        got, want = P.blocks(untied, self.pools, x), P.C.blocks(self.shared, self.pools, x)
        for c in NAMES:
            torch.testing.assert_close(got[c], want[c], rtol=0, atol=0)

    def test_one_parcels_loss_moves_only_its_copy(self):
        untied = P.Untied(self.shared, NAMES)
        P.blocks(untied, self.pools, crops())["g01"].square().sum().backward()
        for c in NAMES:
            grad = sum(float(p.grad.abs().sum()) for p in untied.nets[c].parameters() if p.grad is not None)
            if c == "g01":
                self.assertGreater(grad, 0.0)
            else:
                self.assertEqual(grad, 0.0)

    def test_encoder_and_shared_path(self):
        untied = P.Untied(self.shared, NAMES)
        self.assertIs(P.encoder(untied, "g02"), untied.nets["g02"])
        self.assertIs(P.encoder(self.shared, "g02"), self.shared)
        x = crops(1)
        torch.testing.assert_close(P.blocks(self.shared, self.pools, x)["g00"], P.C.blocks(self.shared, self.pools, x)["g00"])
        t = torch.randn(2, 5)
        self.assertTrue(torch.equal(untied.project(t), t))

    def test_flag_parses(self):
        with self.assertRaises(SystemExit):  # a bank that does not exist, after the flag parsed
            P.main(["no_bank", "out", "warm", "10", "5", "--seed", "1", "--parcels", "stage145", "--untied"])


if __name__ == "__main__":
    unittest.main()
