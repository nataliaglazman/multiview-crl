"""Stage 332: tests of the drawn scenes.   python -m unittest -v test_scenes332   (in this folder)"""
import unittest

import numpy as np
import torch

import scenes332 as S

torch.set_num_threads(1)
D = torch.float64
CLEAR = S.FACTORS[:6]
LIMIT = {"hill": 3 ** .5, "sun": 3 ** .5, "boat": 3 ** .5, "house": 1.4 * 3 ** .5, "cloud": 1.4 * 3 ** .5, "tree": (1 + .5 ** .5) * 3 ** .5,
         "disc": (.6 * 1.4 + .8) * 3 ** .5, "stripes": (.6 * 1.4 + .8) * 3 ** .5}   # the most extreme value that the graph can make
DRAWN = {name: (limit + .3 * 3 ** .5) / 1.09 ** .5 for name, limit in LIMIT.items()}   # and the most extreme one that is ever drawn


def column(name):
    return S.FACTORS.index(name)


class Graph(unittest.TestCase):
    def setUp(self):
        self.z, self.own = S.draw_factors(np.random.default_rng(1), 200_000)

    def test_every_factor_has_mean_0_and_sd_1(self):
        np.testing.assert_allclose(self.z.mean(0), 0, atol=.01)
        np.testing.assert_allclose(self.z.std(0), 1, atol=.01)
        np.testing.assert_allclose(self.own.std(0), 1, atol=.01)

    def test_each_child_is_its_causes_and_its_own_part(self):
        x = np.column_stack([self.z, self.own])
        for j, name in enumerate(S.FACTORS):
            want = np.zeros(16)
            for cause, w in S.CAUSES.get(name, {}).items():
                want[column(cause)] = w
            want[8 + j] = {"hill": 1, "sun": 1, "boat": 1, "tree": .5 ** .5}.get(name, .8)
            np.testing.assert_allclose(self.z[:, j], x @ want, atol=1e-9)

    def test_own_parts_are_unrelated_to_each_other_and_to_the_causes(self):
        together = np.corrcoef(self.own.T)
        self.assertLess(np.abs(together - np.eye(8)).max(), .01)
        for j, name in enumerate(S.FACTORS):
            for cause in S.CAUSES.get(name, {}):
                self.assertLess(abs(np.corrcoef(self.own[:, j], self.z[:, column(cause)])[0, 1]), .01)

    def test_disc_and_stripes_hang_in_the_graph_in_the_same_way(self):
        c = np.corrcoef(self.z.T)
        twin = {"disc": "stripes", "house": "cloud", "hill": "sun", "tree": "tree", "boat": "boat"}
        for a, b in (("disc", "house"), ("disc", "hill"), ("disc", "tree"), ("disc", "boat"), ("house", "tree")):
            self.assertAlmostEqual(c[column(a), column(b)], c[column(twin[a]), column(twin[b])], delta=.015)
        self.assertLess(abs(c[column("disc"), column("stripes")]), .01)

    def test_nothing_goes_beyond_its_limits(self):
        for name, limit in LIMIT.items():
            self.assertLessEqual(np.abs(self.z[:, column(name)]).max(), limit + 1e-9)


class Dimming(unittest.TestCase):
    def test_only_that_layer_changes_and_in_proportion(self):
        p = S.parts("example", 3, 0, 40, dtype=D)
        full = S.compose(p)
        for name in S.FAINT:
            for s in (*S.STRENGTHS[1:], 0.):
                gone = full - S.compose(p, {name: s})
                want = torch.as_tensor(p["gain"])[..., None, None] * (1 - s) * p[name]
                self.assertLess(float((gone - want).abs().max()), 1e-12)
            self.assertGreater(float(p[name].abs().amax((-1, -2)).min()), .1)   # and there is something to dim in every picture

    def test_the_same_scenes_looks_and_noise_come_back(self):
        full = S.parts("train", 4, 7, 30)
        for name, strength in S.SETS.items():
            again = S.scenes("train", 4, 7, 30, strength)
            np.testing.assert_array_equal(again["z"], full["z"])
            np.testing.assert_array_equal(again["own"], full["own"])
            self.assertTrue(torch.equal(again["pictures"], S.compose(full, strength)))
        self.assertEqual(sorted(S.SETS), sorted(["full"] + [f"{f}{s}" for f in S.FAINT for s in ("20", "10", "05", "02")]))
        self.assertEqual([S.SETS[k] for k in ("disc20", "stripes02")], [{"disc": .2}, {"stripes": .02}])

    def test_a_clear_factor_cannot_be_dimmed_by_mistake(self):
        with self.assertRaises(AssertionError):
            S.scenes("train", 0, 0, 2, {"house": .1})


class Drawing(unittest.TestCase):
    def setUp(self):
        self.z = torch.as_tensor(S.parts("example", 2, 0, 150)["seen"][:, 0])
        self.pushed = {}
        for name, limit in DRAWN.items():   # one factor at its limits (and in between), all others as they were
            self.pushed[name] = []
            for value in (-limit, 0., limit):
                z = self.z.clone(); z[:, column(name)] = value
                self.pushed[name].append(z)

    def test_a_factor_moves_only_its_own_object(self):
        for look in S.LOOKS:
            for name in CLEAR:
                pictures = [S.objects(z, look) for z in self.pushed[name]]
                moved = torch.maximum((pictures[1] - pictures[0]).abs(), (pictures[2] - pictures[1]).abs()).amax(0)
                x0, x1, y0, y1 = S.BOX[name]
                self.assertGreater(float(moved.max()), .1, (look, name))
                moved[y0:y1, x0:x1] = 0
                self.assertEqual(float(moved.max()), 0., (look, name))
                for z in self.pushed[name]:
                    for faint in S.FAINT:   # and never the faint layers
                        self.assertTrue(torch.equal(S.layer(z, look, faint), S.layer(self.z, look, faint)))

    def test_a_faint_factor_changes_only_its_own_layer(self):
        for look in S.LOOKS:
            for name, other in (S.FAINT, S.FAINT[::-1]):
                for z in self.pushed[name]:
                    self.assertTrue(torch.equal(S.objects(z, look), S.objects(self.z, look)))
                    self.assertTrue(torch.equal(S.layer(z, look, other), S.layer(self.z, look, other)))

    def test_no_clear_object_reaches_the_disc(self):
        at = torch.arange(64, dtype=D) + .5
        away = ((at.reshape(1, -1) - 50) ** 2 + (at.reshape(-1, 1) - 20) ** 2).sqrt()
        largest = 5 + .9 * DRAWN["disc"]
        for look in S.LOOKS:
            for name in CLEAR:
                for z in self.pushed[name]:
                    empty = (S.objects(z, look) - S.PAPER[look]).abs().amax(0)
                    self.assertLess(float(empty[away < largest + 1].max()), .003, (look, name))

    def test_every_object_stays_inside_the_picture_and_its_box(self):
        for name in ("sun", "cloud", "tree", "house", "boat", "disc"):
            for z in self.pushed[name]:
                if name == "disc":
                    drawn = [S.layer(z, look, name).abs() for look in S.LOOKS]
                    x0, x1, y0, y1 = S.BOX[name]
                    rim = max(float(torch.cat([d[:, y0, x0:x1], d[:, y1 - 1, x0:x1], d[:, y0:y1, x0], d[:, y0:y1, x1 - 1]], 1).max()) for d in drawn)
                    self.assertLess(rim, .005)
                    continue
                for who, inside, _ in S.shapes(z):
                    if who == name:
                        edge = torch.maximum(S.soft(inside), S.line(inside))
                        sides = [edge[:, 0], edge[:, :, 0], edge[:, :, -1]] + ([edge[:, -1]] if name not in ("tree", "house") else [])
                        self.assertLess(max(float(e.max()) for e in sides), .005, name)

    def test_a_tiny_step_never_changes_a_picture_much(self):
        """No false dots, holes or jumps, also when a centre falls exactly on a pixel."""
        z = self.z.repeat(4, 1)
        on_a_pixel = (torch.arange(len(z), dtype=D) % 18 + 25.5 - 34) / 3.8   # the cloud's centre on a pixel's centre, or a hair beside it
        z[:, column("cloud")] = on_a_pixel + torch.tensor([0., 1e-6, 1e-4, 1e-2], dtype=D).repeat_interleave(len(self.z))
        for look in S.LOOKS:
            for name in S.FACTORS:
                step = z.clone(); step[:, column(name)] += 1e-3
                draw = (lambda q: S.layer(q, look, name)) if name in S.FAINT else (lambda q: S.objects(q, look))
                self.assertLess(float((draw(step) - draw(z)).abs().max()), .012, (look, name))   # 1.2 grey levels in 100 per pixel moved, at most ten pixels a unit

    def test_the_stripes_cover_the_whole_picture(self):
        for look in S.LOOKS:
            moved = (S.layer(self.pushed["stripes"][2], look, "stripes") - S.layer(self.pushed["stripes"][0], look, "stripes")).abs().amax(0)
            for a in range(0, 64, 16):
                for b in range(0, 64, 16):
                    self.assertGreater(float(moved[a:a + 16, b:b + 16].max()), .05)

    def test_equal_amounts(self):
        z = torch.as_tensor(S.draw_factors(np.random.default_rng(3), 1500)[0]); h = 1e-3; amount = {}
        for look in S.LOOKS:
            for name in S.FACTORS:
                up, down = z.clone(), z.clone(); up[:, column(name)] += h; down[:, column(name)] -= h
                draw = (lambda q: S.layer(q, look, name)) if name in S.FAINT else (lambda q: S.objects(q, look))
                amount[look, name] = float((((draw(up) - draw(down)) / (2 * h)) ** 2).sum((1, 2)).mean())
        for look in S.LOOKS:
            for name in S.FAINT:
                self.assertAlmostEqual(amount[look, name], 2., delta=.05)
            self.assertGreater(min(amount[look, name] for name in CLEAR), 2.)   # every clear factor changes a picture more than they do


class Looks(unittest.TestCase):
    def test_the_looks_agree_on_every_factor_up_to_a_small_error(self):
        p = S.numbers(np.random.default_rng(5), 20_000)
        z, seen = p["z"], p["seen"]
        np.testing.assert_allclose(seen.std(0), 1, atol=.02)
        for j, name in enumerate(S.FACTORS):
            self.assertAlmostEqual(np.corrcoef(seen[:, 0, j], seen[:, 1, j])[0, 1], 1 / 1.09, delta=.008)
            for look in (0, 1):
                self.assertAlmostEqual(np.corrcoef(seen[:, look, j], z[:, j])[0, 1], 1 / 1.09 ** .5, delta=.006)
            self.assertLessEqual(np.abs(seen[..., j]).max(), DRAWN[name] + 1e-9)
        errors = (seen * 1.09 ** .5 - z[:, None]).reshape(len(z), 16)
        c = np.corrcoef(np.column_stack([errors, z]).T) - np.eye(24)
        self.assertLess(np.abs(c[:16]).max(), .03)   # the errors have nothing to do with each other, nor with any factor
        np.testing.assert_allclose(errors.std(0), .3, atol=.005)

    def test_the_two_looks_share_nothing_but_the_scene(self):
        p = S.parts("train", 5, 0, 3000)
        x = np.column_stack([p["gain"], p["shift"], p["z"]])
        c = np.corrcoef(x.T) - np.eye(12)
        self.assertLess(np.abs(c[:4]).max(), .08)   # contrast and brightness: unrelated between the looks, and to every factor
        a, b = p["noise"][:200, 0].flatten(), p["noise"][:200, 1].flatten()
        self.assertLess(abs(float((a * b).mean())), .006)
        self.assertAlmostEqual(float(p["noise"][:200].std()), 1, delta=.01)
        self.assertGreaterEqual(p["gain"].min(), .85); self.assertLessEqual(p["gain"].max(), 1.15)
        self.assertLessEqual(np.abs(p["shift"]).max(), .08)

    def test_no_value_is_cut_off(self):
        x = S.scenes("train", 6, 0, 500)["pictures"]
        self.assertTrue(bool(torch.isfinite(x).all()))
        self.assertGreater(float(x.min()), -.3); self.assertLess(float(x.max()), 1.4)
        self.assertGreater(len(torch.unique(x)), 1_000_000)


class Streams(unittest.TestCase):
    def test_repeatable_and_never_the_same_twice(self):
        a, b = S.scenes("train", 1, 0, 50), S.scenes("train", 1, 0, 50)
        self.assertTrue(torch.equal(a["pictures"], b["pictures"]))
        seen = [S.draw_factors(np.random.default_rng([332, S.KINDS[k], seed, pool]), 200)[1] for k in S.KINDS for seed in (0, 1, 2) for pool in (0, 1, 2)]
        self.assertEqual(len(np.unique(np.concatenate(seen)[:, 0])), 200 * len(seen))   # no scene occurs in two streams

    def test_the_held_out_scenes_are_the_recorded_ones(self):
        self.assertEqual({name: S.held_out(name)["sha"] for name in S.SETS}, S.RECORDED)


class Quarter(unittest.TestCase):
    def test_equal_inside_blank_outside_and_the_disc_is_inside(self):
        x = S.scenes("train", 7, 0, 20)["pictures"]
        q = S.quarter(x)
        self.assertTrue(torch.equal(q[..., :32, 32:], x[..., :32, 32:]))
        self.assertEqual(float(q[..., 32:, :].abs().max()), 0); self.assertEqual(float(q[..., :, :32].abs().max()), 0)
        x0, x1, y0, y1 = S.BOX["disc"]
        self.assertTrue(x0 >= 32 and y1 <= 32)


if __name__ == "__main__":
    unittest.main()
