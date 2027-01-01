"""Tests on made-up numbers, before freezing."""
import os
import unittest

os.environ.setdefault("S494_PRIVATE", "/dev/shm/stage494_nothing")
os.environ["S489_TRIAL"] = "1"  # 100 made-up studies and 40 subsets
import numpy as np

import recount494 as R
import swap494 as S

import look471  # noqa: E402,F401
import read420 as A20  # noqa: E402

F1, A9 = S.F1, S.A9


class Tests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(494)

    def test_match(self):
        a, b = self.r.normal(size=(2, 60, 7))
        b += a
        w = np.vstack([np.ones(60), self.r.integers(0, 4, 60)]).astype(float)
        got = S.match(w, a, b)
        twice = np.repeat(np.arange(60), w[1].astype(int))
        for j in range(7):
            self.assertAlmostEqual(got[0, j], np.corrcoef(a[:, j], b[:, j])[0, 1], 12)
            self.assertAlmostEqual(got[1, j], np.corrcoef(a[twice, j], b[twice, j])[0, 1], 12)

    def test_two_trips(self):
        """The second program's two trips are the first one's."""
        import align474 as M

        shared = self.r.normal(size=(300, 12))
        z, train, new = [shared @ self.r.normal(size=(12, 40)) + .8 * self.r.normal(size=(300, 40)) for _ in range(2)], np.arange(200), np.arange(200, 280)
        z = [M.scaled(c, train) for c in z]
        for many in (1, 2):
            a, b = F1.S.trip(M.Step(z, train, new), z, many), R.there_and_back(z, train, new, many)
            self.assertLess(max(np.abs(x - y).max() for x, y in zip(a, b)), 1e-8)

    def test_words_agree(self):
        seen = {}
        for _ in range(4000):
            people, table = self.r.normal(size=(2, 400)) * self.r.uniform(.002, .03), {}
            for a, b in (("x0", "x2"), ("n", "c")):
                own, general = self.r.normal(0, .05, 2)
                for g in (a, b):
                    for o in (a, b):
                        base = .6 + own * (o == a) + general * (g == a)
                        table[g, o] = base + .01 * self.r.normal(size=(3, 1)) + np.hstack([np.zeros((3, 1)), np.tile(people[0] * (o == a) + people[1] * (g == a), (3, 1))])
            f = lambda g, o: table[g, o]
            level = self.r.normal(-.08, .1)
            general = .8 + .02 * self.r.normal(size=(3, 1, 1)) + self.r.uniform(.001, .05) * np.tile(np.concatenate([[0], self.r.normal(size=1000)])[None, :, None], (3, 1, 7))
            own = np.full((3, 1001, 7), .8 + level) + .02 * self.r.normal(size=(3, 1, 1))
            d = (own - general).mean(-1)
            mine = {"1": S.match_word(A20.over(d), d[:, 0])}
            for k, name in (("align", "2"), ("new", "3")):
                loss, o, g = S.cut(f, k)
                self.assertLess(np.abs(loss - o - g).max(), 1e-12)  # the two shares add up to the loss
                mine[name] = S.cost_word(*(A9.ends(x) for x in (o, g, o - g)))
            mine["in one line"] = S.line_of(mine["1"], mine["2"])
            self.assertEqual(mine, R.words(f, general, own))
            for k, v in mine.items():
                seen.setdefault(k, set()).add(v)
        self.assertEqual({k: len(v) for k, v in seen.items()}, {"1": 3, "2": 4, "3": 4, "in one line": 4}, seen)

    def test_known_worlds(self):
        """Readings that lose only the own parts, or only the general pattern: the cut says so."""
        import pc331 as P  # noqa: F401

        n, held = 540, np.arange(540) >= 270
        m = self.r.normal(size=(n, 2)) @ self.r.normal(size=(2, 7)) + .8 * self.r.normal(size=(n, 7))
        m = (m - m.mean(0)) / m.std(0)
        own = F1.own_parts(m, np.flatnonzero(~held))
        general, noise = (m - own)[held], lambda size: size * self.r.normal(size=(270, 7))
        c, o = general + noise(.15), own[held] + noise(.15)
        for name, worse in (("own", (c, .3 * o + noise(.1))), ("general", (c + noise(.6), o))):
            both = {"a": (c, o), "b": worse}
            f = {(g, h): float(S.points(m, both[g][0] + both[h][1], held)["score"][0]) for g in "ab" for h in "ab"}
            loss, part = f["a", "a"] - f["b", "b"], (f["a", "a"] - f["a", "b"] + f["b", "a"] - f["b", "b"]) / 2
            print(f"\n   world '{name}': loss {loss:.3f}, own parts' share {part / loss:.2f}")
            self.assertGreater(loss, .1)
            self.assertTrue(part / loss > .95 if name == "own" else part / loss < .05)

    def test_points_are_the_graphs(self):
        """Without draws the same F1 as with them."""
        m = self.r.normal(size=(240, 7)) @ (np.eye(7) + .3 * self.r.normal(size=(7, 7)))
        m, held = (m - m.mean(0)) / m.std(0), np.arange(240) >= 60
        x = (m + .7 * self.r.normal(size=m.shape))[held]
        a, b = S.points(m, x, held), F1.graphs(m, x, held)
        self.assertEqual([float(a[k][0]) for k in ("score", "hits", "false")], [float(b[k][0]) for k in ("score", "hits", "false")])

    def test_lists(self):
        self.assertEqual((len(S.READ), len(S.WITH), len(S.POINT)), (len(set(S.READ)), len(set(S.WITH)), len(set(S.POINT))))
        for k in S.PAIRS:
            for a, b in S.ways(k):
                for s in S.SEEDS:
                    self.assertIn((a, b, s), S.WITH if k in S.FULL else S.WITH + S.POINT)


if __name__ == "__main__":
    unittest.main()
