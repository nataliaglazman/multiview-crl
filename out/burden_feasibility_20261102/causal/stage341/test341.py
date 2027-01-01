"""Stage 341: tests.   python -m unittest -v test341   (in this folder, on a processor)"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

import rules341 as U
import train341 as A
from train341 import S, T

torch.set_num_threads(1)
real_held = S.held_out


def few(name):
    out = real_held(name)
    return dict(out, pictures=out["pictures"][:60])


def small(steps, seeds, out, name="disc10"):
    with mock.patch.multiple(T, POOL=60, EVERY=10, READS=(0, 10, 20), KEEP=10, MEAN=10), mock.patch.object(S, "held_out", few), contextlib.redirect_stdout(io.StringIO()):
        A.train(name, seeds, steps, Path(out))
    return np.load(Path(out) / "run.npz")


def plain(seed, units=11):
    torch.manual_seed(seed)
    return T.one_network(units), A.one_decoder(units)


class Networks(unittest.TestCase):
    def test_equals_ordinary_autoencoders_and_the_contrastive_start(self):
        x, net = torch.randn(2, 2, 5, 64, 64), A.Autoencoders([4, 5], 11)
        torch.testing.assert_close(net(x), T.Networks([4, 5], 11)(x))   # the same starting encoder as the contrastive runs
        made = net.rebuild(net(x))
        for r, seed in enumerate((4, 5)):
            encoder, decoder = plain(seed)
            for look in (0, 1):
                code = encoder(x[r, look][:, None])
                torch.testing.assert_close(net(x)[r, look], code, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(made[r, look], decoder[0](code).new_tensor(self.by_hand(decoder, code)), atol=1e-5, rtol=1e-4)

    @staticmethod
    def by_hand(decoder, code):
        with torch.no_grad():
            h = decoder[0](code).reshape(-1, 64, 4, 4)
            for layer in list(decoder)[1:]:
                h = layer(h)
        return h[:, 0].numpy()

    def test_the_clip_treats_each_run_alone(self):
        x = torch.randn(2, 2, 8, 64, 64)
        net = A.Autoencoders([1, 2], 11)
        (A.rebuild_loss(net.rebuild(net(x)), x) * torch.tensor([1e4, 1e-3])).sum().backward()   # one run far over the clip, one far below
        net.clip()
        for r, seed in enumerate((1, 2)):
            alone = A.Autoencoders([seed], 11)
            (A.rebuild_loss(alone.rebuild(alone(x[r:r + 1])), x[r:r + 1]) * (1e4, 1e-3)[r]).sum().backward()
            self.assertEqual(float(nn.utils.clip_grad_norm_(alone.parameters(), 2.)) > 2, r == 0)
            for p, q in zip(net.weights, alone.weights):
                torch.testing.assert_close(p.grad[2 * r:2 * r + 2], q.grad, atol=1e-6, rtol=1e-3)


class Training(unittest.TestCase):
    def test_together_equals_alone_and_going_on(self):
        with tempfile.TemporaryDirectory() as d:
            both = small(20, [1, 2], d + "/both")
            for r, seed in enumerate((1, 2)):
                alone = small(20, [seed], f"{d}/{seed}")
                moved = np.abs(alone["codes"][-1] - alone["codes"][0]).max()
                self.assertGreater(moved, .001)
                self.assertLess(np.abs(both["codes"][:, r] - alone["codes"][:, 0]).max(), .01 * moved)
            small(10, [1, 2], d + "/parts")
            np.testing.assert_allclose(small(20, [1, 2], d + "/parts")["codes"], both["codes"], atol=1e-6)
            with self.assertRaises(AssertionError):
                small(20, [1, 2], d + "/parts", "disc05")

    def test_each_look_rebuilds_its_own_picture_and_learns(self):
        middle, spread = A.scale("disc10", "cpu")
        self.assertEqual(middle.shape, (1, 2, 1, 64, 64))
        x = S.scenes("calibrate", 341, 0, 2000, S.SETS["disc10"])["pictures"]
        z = (x[:64].transpose(0, 1)[None] - middle) / spread
        whole = (x.transpose(0, 1)[None] - middle) / spread
        self.assertAlmostEqual(float(whole.square().mean()), 1, places=3)
        torch.testing.assert_close(A.rebuild_loss(torch.zeros_like(z), z)[0], z.square().mean())
        net = A.Autoencoders([1], 11)
        opt, first = torch.optim.AdamW(net.parameters(), lr=1e-3), None
        for _ in range(150):
            loss = A.rebuild_loss(net.rebuild(net(x[:64].transpose(0, 1)[None])), z).sum()
            first = first or float(loss)
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertLess(float(loss), .7 * first)


class Rules(unittest.TestCase):
    def reads(self, good, high=.7, low=.0):
        r = np.full((10, 2), high); r[good:, 1] = low   # one look alone is not enough
        return r

    def word(self, a, b, late=None, twin=.8, end=None):
        by = {20000: self.reads(a), 40000: self.reads(b) if late is None else late, 50000: self.reads(b)}
        return U.setting(by, np.full((3, 2), twin))

    def test_words(self):
        self.assertEqual(self.word(0, 8), ("held", 8, 50000))
        self.assertEqual(self.word(9, 2), ("held", 9, 20000))
        self.assertEqual(self.word(2, 2), ("missed", 2, 50000))
        self.assertEqual(self.word(0, 3)[0], "in part")
        self.assertEqual(self.word(0, 0, twin=.59)[0], "no word")
        up = {20000: self.reads(0), 40000: self.reads(0), 50000: self.reads(0, low=.05)}
        self.assertEqual(U.setting(up, np.full((3, 2), .8))[0], "still climbing")
        self.assertEqual(U.setting({**up, 80000: self.reads(0, low=.3), 100000: self.reads(0, low=.3)}, np.full((3, 2), .8)), ("missed", 0, 100000))

    def test_rules_2_and_3(self):
        w = lambda *a: dict(zip(("full", "10", "05", "02"), a))
        self.assertEqual(U.outside(w("held", "held", "missed", "missed")), ("missed outside our simulator", "05"))
        self.assertEqual(U.outside(w("in part", "missed", "missed", "missed"))[0], "not shown")
        self.assertEqual(U.outside(w("held", "held", "in part", "still climbing"))[0], "not shown")
        self.assertIn("specific", U.compare("held", "held")); self.assertIn("both", U.compare("missed", "held"))
        self.assertIn("width", U.compare("missed", "in part")); self.assertEqual(U.compare("in part", "held"), "not settled")


if __name__ == "__main__":
    unittest.main()
