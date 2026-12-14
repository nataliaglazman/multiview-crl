"""Tests for stage 170's gates (rules in HANDOFF section 6, written 9 Dec 22:43): with every gate at 1 the gated loss
is the recipe's own loss (training.main_conv_synthetic.contrastive_loss, standardized InfoNCE) on all 12 outputs, and
with the first 8 at 1 and the rest at 0 it is the recipe's loss on 8 units, stage 167's; the logits get a gradient
through the standardization; a scalar gate before standardizing would not (why the gate comes after); the
temperature schedule, the start and the layout of variable-width blocks.
"""

import unittest

import numpy as np
import torch

import parcel_warm as P  # noqa: I001 (puts stage 145 on the path)
import crop_warm as C  # noqa: E402


def recipe_args(units):
    args = C.load_warm().run_args()
    args.contrastive_loss_type, args.content_channels = "infonce", units
    return args


def pooled(b=16, latent=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(b, latent, generator=g)
    return torch.cat([z + 0.3 * torch.randn(b, latent, generator=g), z + 0.3 * torch.randn(b, latent, generator=g)])


class Model:
    """What contrastive_loss needs of a model without a projection head."""

    @staticmethod
    def project(x):
        return x


class Gates(unittest.TestCase):
    def setUp(self):
        import training.main_conv_synthetic as T

        self.T = T
        self.sim, self.crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()

    def test_recipe_standardizes(self):
        self.assertTrue(recipe_args(8).standardize_code)

    def test_all_on_is_the_recipes_loss_on_12(self):
        x, args = pooled(), recipe_args(12)
        got = P.gated_loss(x, torch.ones(12), args, self.sim, self.crit)
        want = self.T.contrastive_loss(x, Model, args, self.sim, self.crit, None)
        torch.testing.assert_close(got, want)

    def test_first_8_on_is_stage_167s_loss(self):
        x, args = pooled(), recipe_args(8)
        gate = torch.zeros(12)
        gate[:8] = 1
        got = P.gated_loss(x, gate, args, self.sim, self.crit)
        want = self.T.contrastive_loss(x, Model, args, self.sim, self.crit, None)
        torch.testing.assert_close(got, want)

    def test_logits_get_a_gradient(self):
        x, args = pooled(), recipe_args(8)
        gates = P.Gates(1, 12, 8)
        noise = gates.noise(torch.Generator().manual_seed(0))
        loss = P.gated_loss(x, gates.sample(noise, 1.0)[0], args, self.sim, self.crit)
        loss.backward()
        self.assertGreater(float(gates.logits.grad.abs().sum()), 1e-4)

    def test_a_gate_before_standardizing_is_divided_out(self):
        x = pooled()
        b = x.shape[0] // 2
        hz = torch.stack([x[:b], x[b:]])
        standard = lambda h: (h - h.mean(1, keepdim=True)) / (h.std(1, keepdim=True) + 1e-6)  # noqa: E731
        gate = torch.rand(12) + 0.1
        torch.testing.assert_close(standard(hz * gate), standard(hz), atol=1e-4, rtol=1e-4)

    def test_start_and_width(self):
        g = P.Gates(16, 12, 8)
        self.assertEqual(g.state()["widths"], [8] * 16)
        self.assertAlmostEqual(float(g.expected_width().mean()), 8 * torch.sigmoid(torch.tensor(2.0)).item()
                               + 4 * torch.sigmoid(torch.tensor(-2.0)).item(), places=5)

    def test_temperature(self):
        self.assertAlmostEqual(P.temperature(1, 40000), 1.0)
        self.assertAlmostEqual(P.temperature(40000, 40000), 0.05)
        self.assertTrue(P.temperature(1, 40000) > P.temperature(20000, 40000) > P.temperature(40000, 40000))

    def test_layout(self):
        names, latent = ["g00", "g01", "g02"], 4
        code = [np.arange(2 * 12).reshape(2, 12) + 100 * v for v in range(2)]
        out, layout = P.gated_layout(code, names, latent, [[0, 2], [], [1, 2, 3]])
        self.assertEqual(layout, {"g00": (0, 2), "g01": (2, 2), "g02": (2, 5)})
        np.testing.assert_array_equal(out[0][0], [0, 2, 9, 10, 11])
        _, layout = P.gated_layout(code, names, latent, [[0, 2], [], [1, 2, 3]], at_least_one=[0, 3, 1])
        self.assertEqual(layout["g01"], (2, 3))

    def test_empty_block_reads_zero(self):
        code = [np.random.default_rng(v).normal(size=(50, 3)) for v in range(2)]
        zc = np.random.default_rng(5).normal(size=(50, 10))
        row = P.evaluate(code, zc, ["g00", "g01"], {"g00": (0, 0), "g01": (0, 3)}, lambda z, y: 0.5)
        self.assertEqual(set(row["t1"]["g00"].values()), {0.0})
        self.assertEqual(set(row["t1"]["g01"].values()), {0.5})
        self.assertEqual(row["cross_view_r"]["g00"], 0.0)

    def test_flags(self):
        base = ["bank", "out", "cold", "10", "5", "--seed", "1", "--parcels", "stage145"]
        for extra in (["--gates"], ["--gate-cost", "0.1"], ["--gates", "--gate-cost", "-1"],
                      ["--gates", "--gate-cost", "0.1", "--real"]):
            with self.assertRaises(SystemExit):
                P.main(base + extra)


if __name__ == "__main__":
    unittest.main()
