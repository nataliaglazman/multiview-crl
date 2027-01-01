"""Tests of ways323.py on made-up people (stage 318's world318.py). Run side by side: python -m unittest test_ways323.Pieces | .Whole"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import world318 as X
import test_bias318 as Q
import bias304 as F
import both304 as B
import code_to_code as T
import check323
import ways323 as M


class Pieces(unittest.TestCase):
    def test_words(self):
        d = lambda x, s: {"delta": x, "seeds": s}
        self.assertEqual([M.word_help(d([-.02, -.03, -.01], [-.02, -.01, -.03])), M.word_help(d([.02, .01, .03], [.02, .01, .03])), M.word_help(d([-.02, -.03, -.01], [-.02, .001, -.03])),
                          M.word_help(d([-.02, -.03, .001], [-.02, -.01, -.03])), M.word_help(d([-.009, -.012, -.006], [-.009, -.01, -.008])),
                          M.word_help(d([.009, .006, .012], [.009, .01, .008]))], ["it helps", "it hurts", "unclear", "unclear", "unclear", "unclear"])
        v = lambda x, p: {"delta": x, "pairs": p}
        self.assertEqual([M.word_lesion(v([-.06, -.09, -.01], [-.09, -.01])), M.word_lesion(v([-.059, -.09, -.01], [-.09, -.01])), M.word_lesion(v([.07, .01, .1], [.01, .1])),
                          M.word_lesion(v([-.07, -.1, -.01], [-.09, .001]))], ["the regional code leaves less bias", "no clear difference", "the regional code leaves more bias", "no clear difference"])
        g = {"reads": .0019, "bias as now": .0019, "nothing adjusted": 1e-12}
        self.assertTrue(M.passed(g))
        for k, x in (("reads", .0021), ("bias as now", .0021), ("nothing adjusted", 1e-8)):
            self.assertFalse(M.passed({**g, k: x}))

    def test_fewer(self):
        """All numbers: the code untouched. Fewer: the strongest directions of the training people's scaled code, whatever the others look like,
        and still in their natural proportions after the reader has scaled every column to size one."""
        r = np.random.default_rng(0)
        x = r.standard_normal((90, 12)) @ r.standard_normal((12, 12)) + 3
        self.assertIs(M.fewer(x, 60, 0), x)
        got, other = M.fewer(x, 60, 4), x.copy()
        other[60:] = r.standard_normal((30, 12)) * 50
        np.testing.assert_array_equal(M.fewer(other, 60, 4)[:60], got[:60])
        s = np.sort(np.linalg.eigvalsh(np.corrcoef(x[:60].T)))[::-1][:4]
        np.testing.assert_allclose(np.linalg.eigvalsh(np.cov(got[:60].T, bias=True))[::-1], s, atol=1e-10)
        scaled = T.standardize(got[:60], got[60:])[0]
        np.testing.assert_allclose(np.linalg.eigvalsh(np.cov(scaled.T, bias=True))[::-1], s / s.mean(), atol=1e-10)

    def test_settings(self):
        """"as now" is stage 304's reader. With the outcome's settings and full penalties the outcomes are predicted as before, and a treatment
        that is a copy of its outcome is predicted as the outcome."""
        r = np.random.default_rng(1)
        x, m = r.standard_normal((160, 40)), r.standard_normal((160, 1))
        y = np.tanh(x[:, :6]) @ r.standard_normal((6, 5)) + r.standard_normal((160, 5))
        a = np.c_[y[:, :2], r.standard_normal((160, 3))]
        pm, got = M.fold_fits(x[:120], x[120:], m[:120], a[:120], y[:120])
        old = F.reader(*T.standardize(x[:120], x[120:]), np.hstack([m, a, y])[:120])["kernel"]
        np.testing.assert_allclose(np.hstack([pm, *got["as now"]]), old, atol=1e-9)
        np.testing.assert_allclose(got["same settings"][1], got["as now"][1], atol=1e-7)
        np.testing.assert_allclose(got["a tenth"][0][:, :2], got["a tenth"][1][:, :2], atol=1e-7)
        self.assertGreater(np.abs(got["a tenth"][1] - got["same settings"][1]).max(), .05)

    def test_the_two_ends(self):
        """"as now" is bias304.estimate to rounding. The measure itself leaves no bias; a code of pure noise leaves all of it, whatever the way."""
        r = np.random.default_rng(2)
        m, held = r.standard_normal((400, 1)), np.arange(400) >= 240
        with X.tables():
            for x, most in ((m + 0, .06), (r.standard_normal((400, 60)), None)):
                price, unread, bias, spread = M.estimate(x, m, ["x"], held, 0, k=60)
                old = F.estimate({"c": x}, m, ["x"], held, 0, k=60)
                np.testing.assert_allclose(price, old["price"], atol=1e-12)
                np.testing.assert_allclose(unread, old["unread"]["c"], atol=1e-9)
                np.testing.assert_allclose(bias[0], old["bias"]["c"], atol=1e-9)
                self.assertEqual((bias.shape, spread.shape), ((4, 1001, 1), (4, 1)))
                for way in range(3):
                    self.assertLess(abs(bias[way, 0, 0] - (0 if most else price[0, 0])), most or .07, M.WAYS[way])


class Whole(unittest.TestCase):
    def test_from_the_files_to_the_words(self):
        """Every part by its own command on the files the earlier stages left; then a changed saved number, and a control that fails."""
        with tempfile.TemporaryDirectory() as tmp, X.tables(), mock.patch.object(M, "CONTROL", .05):  # six measures and ten studies are noisier
            adni = X.make(tmp, "better")
            X.for_part2(tmp)
            parts, new, old = adni / "stage323" / "parts", adni / "stage318" / "parts", adni / "stage304/bias/parts"
            parts.mkdir(parents=True)
            for s, h, c, n, chunk in M.PARTS:
                with mock.patch.object(sys, "argv", ["ways323.py", "part", str(parts / f"{M.name_of(s, h, c, n, chunk)}.npz"), "--set", s, "--how", h, "--code", c, "--numbers", str(n),
                                                     "--chunk", chunk, "--measures", str(adni / "measures.json"), "--adni", str(adni), *Q.FLAGS]):
                    M.main()
            a = SimpleNamespace(out=adni / "o.json", parts=parts, parts318=new, parts304=old)
            M.join(a)
            self.assertTrue(M.rule(a.out, adni / "r.txt"))
            text, d = (adni / "r.txt").read_text(), json.loads(a.out.read_text())
            self.assertEqual(text.count("PASSES"), 2)
            self.assertLess(check323.main(a.out, parts, new, old), 1e-12)
            for k in ("reads", "bias as now", "nothing adjusted"):
                self.assertLess(d["gate"][k], 1e-9)
            self.assertAlmostEqual(d["average"]["E 0 a tenth"]["bias"][0] - d["average"]["E 0 as now"]["bias"][0], d["average"]["E 0 a tenth"]["delta"][0], places=12)
            blind = {**d, "control": {**d["control"], "a tenth": d["control"]["nothing adjusted"] - .03}}
            a.out.write_text(json.dumps(blind))
            M.rule(a.out, adni / "blind.txt")
            self.assertEqual((adni / "blind.txt").read_text().count("NOT READ"), 0)
            a.out.write_text(json.dumps({**d, "control": {**d["control"], "a tenth": d["control"]["nothing adjusted"] - .06}}))
            M.rule(a.out, adni / "blind.txt")
            self.assertEqual((adni / "blind.txt").read_text().count("NOT READ"), 3)
            x = dict(np.load(old / "two_T1_R_0of1.npz"))
            np.savez(old / "two_T1_R_0of1.npz", **{**x, "bias": x["bias"] + 2.1e-3})
            M.join(a)
            self.assertFalse(M.rule(a.out, adni / "bad.txt"))
            self.assertNotIn("RULE", (adni / "bad.txt").read_text())


if __name__ == "__main__":
    unittest.main()
