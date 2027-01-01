"""Tests of gentle329.py on made-up people and made-up codes; the only real numbers used are ones the paper already has (stage 306).   bash run329.sh test"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import check329 as K
import gentle329 as G


def world(n=300, seed=0):
    """Made-up people: seven factors in a chain, their own parts, and three codes: all factors, all but the first, none."""
    rng = np.random.default_rng(seed)
    own, adjacency = rng.standard_normal((n, 7)), np.zeros((7, 7))
    z = own.copy()
    for j in range(1, 7):
        adjacency[j - 1, j] = 1
        z[:, j] = .5 * z[:, j - 1] + np.sqrt(.75) * own[:, j]
    G.NOW["people"] = (z, adjacency, own)
    turn = rng.standard_normal((7, 10))
    return {"all": z @ turn + .1 * rng.standard_normal((n, 10)), "one lost": z[:, 1:] @ turn[1:] + .1 * rng.standard_normal((n, 10)), "none": rng.standard_normal((n, 10))}


class Words(unittest.TestCase):
    def test_borders(self):
        self.assertEqual([G.word_lead(x) for x in ([.025, .001, .05], [.03, -.001, .05], [.024, .001, .05], [.02, .01, .0249], [-.03, -.05, -.01])], ["holds", "partly", "partly", "goes", "goes"])
        self.assertEqual([G.word_change(x) for x in ([-.01, -.02, -.001], [-.01, -.02, .001], [-.009, -.02, -.001], [.01, .001, .02], [.01, -.001, .02])], ["less", "no clear change", "no clear change", "more", "no clear change"])
        self.assertEqual([G.word_cost(x) for x in ([1.09, .9, 1.24], [1.09, .9, 1.25], [1.1, .9, 1.2], [1.25, 1.01, 1.5], [1.25, .99, 1.5])], ["nothing", "not decided", "not decided", "something", "not decided"])

    def test_resamples(self):
        rng = np.random.default_rng(0)
        a, b = .3 + .05 * rng.standard_normal((10, 1)) + .2 * rng.standard_normal((10, 100)), .1 + .2 * rng.standard_normal((10, 100))
        v = G.resampled([("a", a), ("b", b)], lambda x, y: x.mean() - y.mean(), n=4000)
        self.assertAlmostEqual(v[0], a.mean() - b.mean(), places=12)
        other, draws = np.random.default_rng(77), []  # the same resampling written out, with other random draws
        for _ in range(4000):
            s, i, j = other.integers(0, 100, 100), other.integers(0, 10, 10), other.integers(0, 10, 10)
            draws.append(np.mean([a[p][s].mean() for p in i]) - np.mean([b[p][s].mean() for p in j]))
        self.assertLess(np.abs(np.quantile(draws, [.025, .975]) - v[1:]).max(), .006)
        same = G.resampled([("a", a), ("a", a)], lambda x, y: x.mean() - y.mean(), n=200)  # one kind of code: drawn together
        self.assertEqual(same, [0, 0, 0])


class Estimates(unittest.TestCase):
    def test_against_a_separate_recount(self):
        import score260

        codes = world()
        studies = G.draw(np.arange(300), range(3))
        for name in ("all", "one lost"):
            x = codes[name]
            both = G.adni(x, studies)
            usual, settled, light = G.paper(x, studies, 1), G.paper(x, studies, 1, settle=True), G.paper(x, studies, .1)
            for t, m in enumerate(studies):
                exact = K.paper(m, x, 1)
                self.assertAlmostEqual(settled[t], exact, delta=2e-5)
                self.assertAlmostEqual(usual[t], exact, delta=1e-3)  # the usual solver stops a little early; its saved numbers must repeat, so it stays
                self.assertAlmostEqual(light[t], K.paper(m, x, .1), delta=1e-4)
                self.assertAlmostEqual(both["as now"][t], K.adni(m, x, score260.GRIDS["wide"], usual=True), delta=1e-8)
                self.assertAlmostEqual(both["a tenth"][t], K.adni(m, x, score260.GRIDS["wide"]), delta=1e-8)

    def test_what_a_code_should_leave(self):
        codes = world(1000, 2)
        studies = G.draw(np.arange(1000), range(30))
        mean = {k: {"paper": np.mean(G.paper(x, studies, .1)), "ADNI": np.mean(G.adni(x, studies)["a tenth"])} for k, x in {**codes, "table": None}.items()}
        for way in ("paper", "ADNI"):
            self.assertLess(abs(mean["all"][way]), .08, mean)
            self.assertGreater(mean["one lost"][way], mean["all"][way] + .03, mean)
            self.assertGreater(mean["table"][way], .4, mean)
            self.assertLess(abs(mean["none"][way] - mean["table"][way]), .08, mean)

    def test_the_papers_own_numbers_repeat(self):
        saved = {tuple(k): e for k, e in json.loads((G.CAUSAL / "stage306/prior/headline.json").read_text())}
        G.NOW["people"] = G.people()
        studies = G.draw(np.arange(1000), range(4))
        for kind in ("contrastive", "autoencoder"):
            for how, x in G.views(kind, 71).items():
                self.assertLess(np.abs(np.array(G.paper(x, studies, 1)) - saved[kind, 10, 71, how][:4]).max(), 1e-4, (kind, how))


class Reading(unittest.TestCase):
    def made(self, lost, gentler):
        """A result file as measure() writes it, with made-up errors: the autoencoder leaves ``lost`` more; the gentler ways take ``gentler`` off both."""
        rng, d = np.random.default_rng(5), {}
        study = {1000: .05 * rng.standard_normal(100), 250: .1 * rng.standard_normal(200)}
        level = {"contrastive": .06, "autoencoder": .06 + lost, "contrastive, 128 units": .05, G.PATTERNS: .05, "true factors": 0, "nothing": .5, "shuffled": .5}
        for kind, seed, how, size in G.jobs():
            for way in ("paper 1", "paper 0.1", "ADNI as now", "ADNI same settings", "ADNI a tenth", "ADNI a hundredth"):
                off = gentler if way in ("paper 0.1", "ADNI a tenth") and kind in G.KINDS else 0
                d.setdefault(f"{kind}; {how}; {size}; {way}", {})[str(seed)] = (level[kind] - off + study[size] + .02 * np.random.default_rng([seed, size]).standard_normal(len(study[size]))).tolist()
        return {"repeats": 1e-9, "compared": 60, "errors": d}

    def read(self, d):
        with tempfile.TemporaryDirectory() as f, contextlib.redirect_stdout(io.StringIO()) as said:
            p = Path(f) / "r.json"
            p.write_text(json.dumps(d))
            done = G.rule(p, Path(f) / "r.txt")
            self.assertEqual(said.getvalue(), (Path(f) / "r.txt").read_text())
        return done, said.getvalue()

    def test_words_and_gates(self):
        G.DRAWS, before = 400, G.DRAWS
        try:
            done, text = self.read(self.made(.05, .02))
            self.assertTrue(done)
            self.assertIn("THE LEAD: HOLDS", text)
            self.assertEqual((text.count(": LESS"), text.count(": NOTHING")), (4, 8), text)
            self.assertIn("THE LEAD: GOES", self.read(self.made(.0, .0))[1])
            words = K.rules(self.made(.05, .02), draws=300)
            self.assertEqual({v for k, v in words.items() if k[0] == "1"}, {"holds"})
            self.assertEqual({v for k, v in words.items() if k[0] == "2"}, {"less"})
            d = self.made(.05, .02)  # one way does not cope with the true factors
            d["errors"]["true factors; both; 1000; ADNI a tenth"]["0"] = [.03] * 100
            done, text = self.read(d)
            self.assertFalse(done)
            self.assertIn("THE LEAD: A WAY OF ADJUSTING IS NOT READ", text)
            self.assertNotIn("RULE", self.read({**self.made(.05, .02), "repeats": 2e-4})[1])
            self.assertNotIn("RULE", self.read({**self.made(.05, .02), "compared": 59})[1])
        finally:
            G.DRAWS = before


if __name__ == "__main__":
    unittest.main()
