"""Stage 332: tests of the trainer.   python -m unittest -v test_train332   (in this folder; the comparison with the study's own code runs on the lab PC only)"""
import contextlib
import functools
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import scenes332 as S
import train332 as T

torch.set_num_threads(1)
try:   # the study's own code
    import data.cluster_batches as cb
    import training.losses as study_losses
    import training.main_conv_synthetic as study
except ImportError:
    study = None


held_out = S.held_out


@functools.lru_cache(None)
def few(name):
    """The first 100 held-out scenes: enough for a test."""
    out = held_out(name)
    return dict(out, pictures=out["pictures"][:100])


def small(steps, seeds, out, mean=10, **k):
    """The trainer with pools of 60 scenes, renewed every 10 steps, read on 100 scenes."""
    a = dict(name="disc20", goal="match", batches="similar", quarter=False) | k
    with mock.patch.multiple(T, POOL=60, EVERY=10, READS=(0, 10, 20, 30), KEEP=10, MEAN=mean), mock.patch.object(S, "held_out", few), contextlib.redirect_stdout(io.StringIO()):
        T.train(a["name"], a["goal"], a["batches"], seeds, steps, Path(out), a["quarter"])
    return np.load(Path(out) / "run.npz")


def make_pair(seed, units):
    torch.manual_seed(seed)
    one = T.one_network(units); two = T.one_network(units); two.load_state_dict(one.state_dict())
    return nn.ModuleList([one, two])


class Network(unittest.TestCase):
    def test_side_by_side_equals_ordinary_networks(self):
        x = torch.randn(3, 2, 5, 64, 64)
        net = T.Networks([4, 5, 6], 11)
        for r, seed in enumerate((4, 5, 6)):
            pair = make_pair(seed, 11)
            for look in (0, 1):
                torch.testing.assert_close(net(x)[r, look], pair[look](x[r, look][:, None]), atol=1e-6, rtol=1e-5)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 3 * 2 * 118_203)
        self.assertGreater(float((net.weights[0][0] - net.weights[0][2]).abs().max()), .01)   # another seed, other weights

    def test_the_clip_is_torchs_clip_for_every_run(self):
        x = torch.randn(2, 2, 32, 64, 64)
        net = T.Networks([1, 2], 11)
        (T.match_loss(net(x)) * torch.tensor([50., .001])).sum().backward()   # one run far over the limit, one far below
        net.clip()
        for r, (seed, scale) in enumerate(((1, 50.), (2, .001))):
            pair = make_pair(seed, 11)
            (T.match_loss(torch.stack([pair[l](x[r, l][:, None]) for l in (0, 1)])[None]) * scale).sum().backward()
            before = nn.utils.clip_grad_norm_(pair.parameters(), 2.)
            self.assertEqual(bool(before > 2), r == 0)
            for look in (0, 1):
                for mine, theirs in zip(net.weights, pair[look].parameters()):
                    torch.testing.assert_close(mine.grad[2 * r + look], theirs.grad, atol=1e-6, rtol=1e-3)


class Loss(unittest.TestCase):
    def test_by_hand(self):
        codes = torch.randn(1, 2, 6, 3, dtype=torch.float64)
        z = [(c - c.mean(0)) / (c.std(0) + 1e-6) for c in codes[0]]
        s = np.array([[float(a @ b / a.norm() / b.norm()) / .1 for b in z[1]] for a in z[0]])
        want = np.mean([np.log(np.exp(s[i]).sum()) - s[i, i] for i in range(6)]) + np.mean([np.log(np.exp(s[:, i]).sum()) - s[i, i] for i in range(6)])
        self.assertAlmostEqual(float(T.match_loss(codes)[0]), want, places=9)

    @unittest.skipUnless(study, "the study's code is on the lab PC")
    def test_the_studys_own_loss_and_neighbours(self):
        codes = torch.randn(2, 2, 32, 11) * torch.linspace(.1, 5, 11) + 3
        for r in (0, 1):
            theirs = study_losses.infonce_loss(study.standardize_contrastive_code(codes[r]), sim_metric=nn.CosineSimilarity(dim=-1), criterion=nn.CrossEntropyLoss(), tau=.1,
                                               estimated_content_indices=[list(range(11))], subsets=[(0, 1)], cross_view_negs_only=True)
            self.assertAlmostEqual(float(T.match_loss(codes)[r]), float(theirs), places=4)
        many = torch.randn(2, 400, 11)
        theirs = cb.nearest_neighbours(torch.cat([many[0], many[1]], 1).numpy(), 31)
        np.testing.assert_array_equal(np.sort(T.nearest(many), 1), np.sort(theirs, 1))

    @unittest.skipUnless(study, "the study's code is on the lab PC")
    def test_the_layers_are_those_of_the_studys_network(self):
        import inspect
        import warm
        source = inspect.getsource(warm.FlatEncoder)
        for piece in ("Conv3d(channels, 16, 4, stride=2, padding=1)", "Conv3d(16, 32, 4, stride=2, padding=1)", "Conv3d(32, 64, 4, stride=2, padding=1)", "Conv3d(64, 64, 4, stride=2, padding=1)"):
            self.assertIn(piece, source)
        self.assertEqual(source.count("GELU()"), 4)


class Batches(unittest.TestCase):
    def test_nearest_by_brute_force(self):
        codes = torch.randn(2, 80, 4)
        f = torch.cat([codes[0], codes[1]], 1).numpy().astype(float)
        f = (f - f.mean(0)) / f.std(0)
        near = T.nearest(codes, 7)
        for i in range(80):
            d = ((f - f[i]) ** 2).sum(1); d[i] = np.inf
            self.assertEqual(set(near[i]), set(np.argsort(d)[:7]))

    def test_pick(self):
        near = T.nearest(torch.randn(2, T.POOL, 11))
        similar, random = T.pick(np.random.default_rng(0), near), T.pick(np.random.default_rng(0))
        for b in (similar, random):
            self.assertEqual(b.shape, (500, 32))
            self.assertTrue(all(len(set(row)) == 32 for row in b))
        self.assertEqual(len(set(similar[:, 0])), 500)   # no scene leads two batches
        self.assertTrue(all(set(row[1:]) == set(near[row[0]]) for row in similar))
        times = np.bincount(random.ravel(), minlength=T.POOL)
        self.assertAlmostEqual(times.mean(), 8); self.assertAlmostEqual(times.std(), 8 ** .5, delta=.25)   # evenly


class Training(unittest.TestCase):
    def side_by_side(self, steps, goal, batches):
        with tempfile.TemporaryDirectory() as d:
            both = small(steps, [1, 2], d + "/both", goal=goal, batches=batches)
            for r, seed in enumerate((1, 2)):
                alone = small(steps, [seed], f"{d}/{seed}", goal=goal, batches=batches)
                moved = np.abs(alone["codes"][-1] - alone["codes"][0]).max()   # how far training moved the codes
                self.assertGreater(moved, .001)
                self.assertLess(np.abs(both["codes"][:, r] - alone["codes"][:, 0]).max(), .002 * moved)

    def test_side_by_side_equals_alone_similar(self):
        self.side_by_side(20, "match", "similar")   # the neighbours are found twice

    def test_side_by_side_equals_alone_random(self):
        self.side_by_side(10, "match", "random")

    def test_side_by_side_equals_alone_twin(self):
        self.side_by_side(10, "labels", "random")

    def test_going_on_equals_an_unbroken_run(self):
        with tempfile.TemporaryDirectory() as d:
            whole = small(30, [3], d + "/whole")
            small(10, [3], d + "/parts"); parts = small(30, [3], d + "/parts")
            np.testing.assert_array_equal(whole["steps"], [0, 10, 20, 30])
            np.testing.assert_array_equal(parts["codes"], whole["codes"])
            with self.assertRaises(AssertionError):   # another run's state is refused
                small(30, [3], d + "/whole", batches="random")

    def test_the_right_pictures_go_in(self):
        for quarter in (False, True):
            seen, drawn, real, forward = [], [], S.scenes, T.Networks.forward
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(S, "scenes", side_effect=lambda *a: drawn.append(a) or real(*a)), \
                    mock.patch.object(T.Networks, "forward", autospec=True, side_effect=lambda net, x: seen.append(x.detach().clone()) or forward(net, x)):
                small(10, [8], d + "/a", name="stripes10", batches="random", quarter=quarter)
            self.assertEqual([a[:5] for a in drawn], [("train", 8, 0, 60, {"stripes": .1})])   # dimmed for training
            cut = S.quarter if quarter else (lambda x: x)
            held = cut(few("stripes10")["pictures"])
            self.assertTrue(torch.equal(seen[0][0].transpose(0, 1), held))                        # and for reading
            pool = cut(real("train", 8, 0, 60, {"stripes": .1})["pictures"]).transpose(0, 1)
            batch = seen[1][0]
            where = [int((pool[0] - b).abs().sum((1, 2)).argmin()) for b in batch[0]]
            self.assertTrue(torch.equal(batch, pool[:, where]))                                   # both looks of the same scenes

    def test_the_twin_is_scored_against_the_factors_of_its_scenes(self):
        with tempfile.TemporaryDirectory() as d:
            got = small(10, [2], d + "/a", mean=1, goal="labels", batches="random")
        self.assertEqual(got["codes"].shape, (2, 1, 2, 100, 8))
        with mock.patch.multiple(T, POOL=60, EVERY=10):
            batch = T.pick(np.random.default_rng([332, 9, 2, 0]))[0]
        new = S.scenes("train", 2, 0, 60, S.SETS["disc20"])
        answer = T.Networks([2], 8)(new["pictures"][batch].transpose(0, 1)[None])[0].detach().double().numpy()
        z, flat = new["z"][batch], lambda a: (a - a.mean(0)) / (a.std(0, ddof=1) + 1e-6)
        want = lambda labels: np.mean([(flat(answer[look]) - flat(labels)) ** 2 for look in (0, 1)])
        self.assertAlmostEqual(float(got["losses"][0, 0]), want(z), places=5)
        self.assertGreater(abs(want(z) - want(z[::-1])), 1e-3)   # labels in the wrong order would show
        exact = torch.as_tensor(z, dtype=torch.float32)[None, None].expand(1, 2, -1, -1) * 7 + 2
        self.assertLess(float(T.label_loss(exact, torch.as_tensor(z, dtype=torch.float32)[None])), 1e-6)   # the right answer in another size costs nothing


if __name__ == "__main__":
    unittest.main()
