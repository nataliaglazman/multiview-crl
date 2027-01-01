"""Stage 490, tests on made-up numbers before freezing.   python test490.py"""
import unittest

import numpy as np

import answer490 as R
import labels490 as B
import recount490 as Q

B.setup()


def world(kind, share, seed, n=272, factors=100, witnesses=9):
    """Left-over parts of T1 and FLAIR, and the witnesses' codes, from louder and quieter factors of which `share` is common.
    equal: every factor is common to that share, in both scan types; clean: FLAIR shows the common content with nothing of its own; mixed: a share of the factors is wholly common, the others wholly of one scan type.
    Every network shows the factors through its own mixture and noise; FLAIR's witnesses are quieter."""
    r = np.random.default_rng([490, seed])
    loud, c, e = np.exp(-.02 * np.arange(factors)), r.normal(size=(n, factors)), r.normal(size=(2, n, factors))
    x = [share**.5 * c + (1 - share) ** .5 * q for q in e]
    if kind == "clean":
        x[1] = c
    if kind == "mixed":
        on = r.permutation(factors) < round(share * factors)
        x = [np.where(on, c, q) for q in e]
    see = lambda v, much=1.0: (x[v] * loud * much) @ r.normal(size=(factors, 512)) / factors**.5 + .3 * r.normal(size=(n, 512))
    return [see(0), see(1)], [[see(v, (1, .7)[v]) for _ in range(witnesses)] for v in range(2)]


class Tests(unittest.TestCase):
    def test_guesses(self):
        for kind in ("equal", "clean", "mixed"):
            for share in (0, .1, .3, .5, .8):
                got = []
                for seed in range(8):
                    left, seen = world(kind, share, seed)
                    k, a = [z @ z.T for z in left], [sum(z @ z.T for z in s) for s in seen]
                    got.append([g[0] for g in R.guesses(np.array([[B.strength(k[v], a[u], np.ones((1, 272))) for u in range(2)] for v in range(2)]))])
                low, high = np.mean(got, 0)
                print(f"true share {share}, {kind}: between {low:.2f} and {high:.2f}", flush=True)
                self.assertLess(low, share + .1)
                self.assertGreater(high, share - .1)

    def test_remains(self):
        """Loud shared content beside quiet content of a known share: the whole way of question 2, with the pairs' lines, gives the known share back; without the correction it doesn't."""
        import align474 as M

        for share in (0, .35, .7):
            r = np.random.default_rng([4901, int(100 * share)])
            n, held = 982, np.arange(982) >= 710
            train, new = np.flatnonzero(~held), np.flatnonzero(held)
            loud, quiet, e = r.normal(size=(n, 25)), r.normal(size=(n, 60)), r.normal(size=(2, n, 60))
            faint = [share**.5 * quiet + (1 - share) ** .5 * q for q in e]
            see = lambda v, mix: np.hstack([(loud + .15 * r.normal(size=loud.shape)) * 1.5, faint[v] * .7]) @ mix + .1 * r.normal(size=(n, 512))
            mix = r.normal(size=(85, 512)) / 85**.5
            z = [M.scaled(see(v, mix), train) for v in range(2)]
            says = [np.hstack([M.scaled(see(v, r.normal(size=(85, 512)) / 85**.5), train) for _ in range(3)]) for v in range(2)]
            s = M.Step(z, train, new)
            t = [a @ b for a, b in zip(z, s.scores)]
            k = int(np.argmax(B.smoothed(np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(t[0][new].T, t[1][new].T)])) < .5))
            left = [a - b for a, b in zip(z, s.change("agree", k))]
            got = []
            for seen in (says, [B.less(x, np.hstack([x[:, :k] for x in t]), train) for x in says]):
                e2 = np.array([[B.strength(left[v][new] @ left[v][new].T, seen[u][new] @ seen[u][new].T, np.ones((1, 272))) for u in range(2)] for v in range(2)])
                got.append([float(g[0]) for g in R.guesses(e2)])
            print(f"beside loud shared content, true share {share}: {got[1][0]:.2f} to {got[1][1]:.2f}; uncorrected {got[0][0]:.2f} to {got[0][1]:.2f}", flush=True)
            self.assertLess(got[1][0], share + .1)
            self.assertGreater(got[1][1], share - .1)
            if share == 0:
                self.assertLess(got[1][1], .15)

    def test_strength(self):
        """Without bias: nothing in common gives 0 on average, and a known covariance comes back; the second program's way agrees; subsets are done as if alone."""
        r, w = np.random.default_rng(5), np.ones((1, 200))
        none = [B.strength(x @ x.T, y @ y.T, w)[0] for x, y in ((r.normal(size=(200, 300)), r.normal(size=(200, 300))) for _ in range(20))]
        self.assertLess(abs(np.mean(none)), 5)
        true = []
        for _ in range(20):
            x = r.normal(size=(200, 30))
            true.append(B.strength(x @ x.T, x @ x.T, w)[0])
        self.assertLess(abs(np.mean(true) - 30), 1.5)
        x, y = r.normal(size=(200, 40)), r.normal(size=(200, 40))
        y[:, :10] += x[:, :10]
        both = B.strength(x @ x.T, y @ y.T, w)[0], Q.halves(x, [y])
        self.assertLess(abs(both[0] - both[1]), .15 * both[0])
        some = r.permutation(200)[:150]
        row = np.isin(np.arange(200), some).astype(float)[None]
        self.assertAlmostEqual(B.strength(x @ x.T, y @ y.T, row)[0], B.strength(x[some] @ x[some].T, y[some] @ y[some].T, np.ones((1, 150)))[0])

    def test_parts(self):
        """Taking the agreeing directions out leaves no trace of them; the second program finds nearly as many."""
        import align474 as M

        r, n = np.random.default_rng(2), 982
        c = r.normal(size=(n, 20))
        code = np.stack([c @ r.normal(size=(20, 60)) + r.normal(size=(n, 30)) @ r.normal(size=(30, 60)) * .7 + .3 * r.normal(size=(n, 60)) for _ in range(2)])
        held = np.arange(n) >= 710
        z = [M.scaled(x, np.flatnonzero(~held)) for x in code]
        s = M.Step(z, np.flatnonzero(~held), np.arange(710, 930))
        for a, b, q in zip(z, s.change("agree", 20), s.scores):
            self.assertLess(np.abs((a - b) @ q[:, :20]).max(), 1e-8)
        self.assertLess(abs(Q.parts(code, held, np.arange(930))[1] - 20), 8)

    def test_words(self):
        self.assertEqual(R.word_1([.03, .02, .04, [.03, .02]]), "HOLDS SHARED BRAIN DETAIL")
        self.assertEqual(R.word_1([.003, -.001, .008, [.003]]), "DOES NOT")
        self.assertEqual(R.word_1([.03, .02, .04, [.07, -.01]]), "CAN'T TELL")
        self.assertEqual(R.word_2([.6, .52, .7], [.8, .7, .9]), "MOSTLY SHARED")
        self.assertEqual(R.word_2([.05, .02, .08], [.2, .1, .3]), "MOSTLY SPECIFIC")
        self.assertEqual(R.word_2([.3, .2, .4], [.55, .45, .63]), "MIXED")
        self.assertEqual(R.one_line("HOLDS SHARED BRAIN DETAIL", "MIXED", [.3, .2, .4]), "THE LABEL IS WRONG FOR A PART THAT COUNTS")
        self.assertEqual(R.one_line("DOES NOT", "MOSTLY SPECIFIC", [.02, .0, .04]), "THE LABEL HOLDS")
        self.assertEqual(R.one_line("DOES NOT", "MIXED", [.3, .2, .4]), "OPEN")

    def test_graph_interval(self):
        import answer489 as K

        x = np.random.default_rng(3).normal(.5, .02, (3, 401))
        self.assertTrue(np.allclose(R.graph_ends(x)[:3], K.ends(x)))


if __name__ == "__main__":
    unittest.main()
