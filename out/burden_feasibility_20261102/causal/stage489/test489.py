"""Tests on made-up numbers, before freezing."""
import unittest

import numpy as np

import answer489 as A
import recount489 as R
import steps489 as F1

import look471  # noqa: E402,F401  (adds the older stages' folders)


class Tests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(489)

    def codes(self, n=300, k=40, shared=12):
        z = self.r.normal(size=(n, shared))
        return [z @ self.r.normal(size=(shared, k)) + .8 * self.r.normal(size=(n, k)) for _ in range(2)]

    def test_trip_is_there_and_back(self):
        import align474 as M

        z, train, new = self.codes(), np.arange(200), np.arange(200, 280)
        z = [M.scaled(c, train) for c in z]
        a, b = F1.S.trip(M.Step(z, train, new), z, 1), R.round_trip(z, train, new)
        self.assertLess(max(np.abs(x - y).max() for x, y in zip(a, b)), 1e-8)

    def test_np(self):
        import styleout418 as Y

        base = self.r.normal(size=(300, 30)) @ self.r.normal(size=(30, 30))
        push = self.r.normal(size=(2, 30)) * 25
        copies = np.stack([base[:100] + self.r.normal(size=(100, 2)) @ push + .05 * self.r.normal(size=(100, 30)) for _ in range(3)], 1)
        mean, sd = base.mean(0), base.std(0) + 1e-12
        d, e, _ = Y.style_directions((base - mean) / sd, (copies - mean) / sd)
        clean, n = R.without_look(base, copies)
        z = (base - mean) / sd
        self.assertEqual(n, d.shape[1])
        self.assertLess(np.abs(clean(base) - (z - (z @ d) @ e)).max(), 1e-6)

    def test_own_parts(self):
        m, train = self.r.normal(size=(300, 7)) @ self.r.normal(size=(7, 7)), np.arange(220)
        a, b = F1.own_parts(m, train), R.specific(m, train)
        self.assertLess(np.abs(a - b).max(), 1e-8)
        for j in range(7):
            self.assertLess(np.abs(np.corrcoef(np.column_stack([a[train, j], np.delete(m, j, 1)[train]]).T)[0, 1:]).max(), 1e-8)

    def test_graphs_are_graph418s(self):
        """Same scores as graph418.one's own lines on the same readings."""
        import graph331 as G
        import pc331 as P

        m = self.r.normal(size=(240, 7)) @ (np.eye(7) + .3 * self.r.normal(size=(7, 7)))
        m, held = (m - m.mean(0)) / m.std(0), np.arange(240) >= 60
        x, n = (m + .7 * self.r.normal(size=m.shape))[held], int(held.sum())
        got = F1.graphs(m, x, held, studies=60, every=40)
        z, truth = P.draw(m, held, range(60))
        w, who = P.subsets(n, round(G.KEEP * n), G.SUBSETS), P.parents(truth)
        full = P.links_of(np.ones((1, n)), x, z)
        want = [P.f1(full, truth)["brain-table"]] + [P.f1(P.links_of(w[i:i + 40], x, z), truth)["brain-table"] for i in range(0, 400, 40)]
        linked = [float(np.mean([full[0][s, who[s, r], P.SEVEN + 3 + r] for r in (0, 1) for s in np.flatnonzero(who[:, r] == q)])) for q in range(7)]
        self.assertTrue(np.array_equal(got["score"], np.concatenate([e[0].mean(1) for e in want])))
        self.assertTrue(np.allclose(got["found"][0], linked))
        self.assertAlmostEqual(got["hits"][0], want[0][1].mean())
        self.assertEqual(got["found"].shape, (401, 7))

    def world(self):
        """Made-up parts of the four versions the words rest on."""
        r, z = self.r, {}
        people = {w: r.normal(size=(401 if w in ("score", "found") else 1001, 7)) for w in ("score", "found", "whole", "own")}
        for v in ("c", "q", "qx", "qx1"):
            level = {w: r.normal(0, 1) for w in people}
            for s in F1.SEEDS:
                one = {}
                for w, start, step, spread in (("score", .65, .05, .012), ("found", .4, .08, .02), ("whole", .5, .03, .01), ("own", .25, .05, .012)):
                    x = start + step * level[w] + .3 * spread * people[w] + spread * r.uniform(0, 1.2) * r.normal(size=(1, 7)) + .3 * spread * r.normal(size=people[w].shape)
                    one[w] = x[:, 0] if w == "score" else x
                z[v, s] = one
        return lambda v, w: np.stack([z[v, s][w] for s in F1.SEEDS])

    def test_words_agree(self):
        import read420 as A20

        seen = {}
        for _ in range(1500):
            get = self.world()
            n = A.Numbers.__new__(A.Numbers)
            n.graph_ends, n.ends = A.ends, A20.over
            n.get = lambda v, w, how="side": get(v, w)
            gap = lambda a, b: A.ends(get(a, "score") - get(b, "score"))
            whole, own, h = n.lost("whole"), n.lost("own"), slice(3, 4)
            links, part = (get("qx1", w)[..., 3] - get("qx", w)[..., 3] for w in ("found", "own"))
            first = {"1": A.graph_word(gap("qx1", "c")), "2": A.cost_word(gap("qx1", "q")), "2, NP": A.cost_word(gap("qx", "q")), "2, trip": A.cost_word(gap("qx1", "qx")), "3": A.harder_word(n.ends(own - whole), (own - whole)[:, 0]),
                     "4": A.guess_word(A.ends(links), links[:, 0], n.ends(part), part[:, 0], n.ends(n.lost("own", h) - n.lost("whole", h)))}
            self.assertEqual(first, R.words(get))
            for k, v in first.items():
                seen.setdefault(k[0], set()).add(v)
        self.assertEqual({k: len(v) for k, v in seen.items()}, {"1": 3, "2": 5, "3": 3, "4": 3}, seen)  # every word can be said

    def test_ends_is_graph418s(self):
        import inspect

        theirs = (F1.C / "stage418/graph/graph418.py").read_text()
        self.assertIn(inspect.getsource(A.ends).strip(), theirs)

    def test_one_line(self):
        lines = {A.line_of(b, c) for b in ("BETTER GRAPH", "WORSE GRAPH", "NO CLEAR DIFFERENCE") for c in ("LOSES SOME", "LOSES A LITTLE", "GAINS", "NO LOSS THAT COUNTS", "CAN'T TELL")}
        self.assertEqual(len(lines), 4)


if __name__ == "__main__":
    unittest.main()
