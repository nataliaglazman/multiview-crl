"""Tests of why318.py on made-up people (world318.py). Run side by side: python -m unittest test_why318.Pieces | .Whole"""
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
import core281 as C
import why318 as W


class Pieces(unittest.TestCase):
    def test_words(self):
        self.assertEqual([W.word(.001, .02), W.word(-.02, -.001), W.word(-.01, .01)], ["mostly noisy learning", "mostly the rest", "both, or unclear"])

    def test_gate(self):
        g = {"reads": .0019, "nothing adjusted": 1e-12}
        self.assertTrue(W.passed(g))
        self.assertFalse(W.passed({**g, "reads": .0021})), self.assertFalse(W.passed({**g, "nothing adjusted": 1e-8}))

    def test_the_split_adds_up(self):
        r = np.random.default_rng(0)
        e, w = ({k: r.standard_normal((3, 1001)) for k in ("price", "found", "clean", "rule")} for _ in range(2))
        d = W.split(e, w)["delta"]
        self.assertAlmostEqual(d["noise"][0] + d["rest"][0], d["shortfall"][0], places=12)
        self.assertAlmostEqual(d["noise"][0] - d["rest"][0], d["noise minus rest"][0], places=12)
        self.assertAlmostEqual(d["found"][0], np.median(e["found"][:, 0]) - np.median(w["found"][:, 0]), places=12)

    def test_thirds(self):
        m = np.arange(12.)[:, None]
        p = m - np.repeat([1., 2., 3.], 4)[:, None]
        np.testing.assert_allclose(W.thirds(p[::-1], m[::-1], np.ones(12, bool))[:, 0], [1, 4, 9])

    def test_the_two_ends(self):
        """Learned without noise: the measure itself leaves no bias, a code of pure noise leaves the bias with nothing adjusted, and reads and prices are bias304's."""
        r = np.random.default_rng(1)
        m, held = r.standard_normal((300, 1)), np.arange(300) >= 180
        codes = {"itself": m, "nothing": r.standard_normal((300, 5)), "some": m + .7 * r.standard_normal((300, 1))}
        with X.tables():
            got, price, seen, scaled = W.clean(codes, m, ["x"], held, 0, k=60)
            old = F.estimate(codes, m, ["x"], held, 0, k=60)
            number = W.one_number(seen, scaled, ["x"], held, 0, k=60)
        for lab in codes:
            np.testing.assert_allclose(got[lab][1], old["unread"][lab], atol=1e-10)
        np.testing.assert_allclose(price, old["price"], atol=1e-12)
        self.assertLess(abs(got["itself"][0][0, 0]), .03)
        self.assertLess(abs(got["nothing"][0][0, 0] - price[0, 0]), .06)
        self.assertTrue(.05 < got["some"][0][0, 0] < price[0, 0] - .05)
        self.assertLess(abs(number["some"][0, 0] - old["bias"]["some"][0, 0]), .06)  # one unit: the code is already one number


class Whole(unittest.TestCase):
    def test_from_the_files_to_the_words(self):
        """Every part by its own command, on the files stages 304, 305 and 318 left; then a changed read must fail the gate."""
        with tempfile.TemporaryDirectory() as tmp, X.tables():
            adni = X.make(tmp, "better")
            with mock.patch.object(Q.M, "JOBS", [j for j in Q.M.JOBS if j[2] == "E"]):
                new, _ = Q.run(adni)
            parts = adni / "stage318" / "why" / "parts"
            parts.mkdir(parents=True)
            for s, h, c in W.PARTS:
                with mock.patch.object(sys, "argv", ["why318.py", "part", str(parts / f"{s}_{h}_{c}.npz"), "--set", s, "--how", h, "--code", c,
                                                     "--measures", str(adni / "measures.json"), "--adni", str(adni), *Q.FLAGS]):
                    W.main()
            a = SimpleNamespace(out=adni / "o.json", parts=parts, parts318=new, parts304=adni / "stage304/bias/parts")
            W.join(a)
            self.assertTrue(W.rule(a.out, adni / "r.txt"))
            text, d = (adni / "r.txt").read_text(), json.loads(a.out.read_text())
            self.assertEqual(sum(text.count(w) for w in ("MOSTLY NOISY LEARNING", "MOSTLY THE REST", "BOTH, OR UNCLEAR")), 2)
            for v in d["settings"].values():
                self.assertAlmostEqual(v["delta"]["noise"][0] + v["delta"]["rest"][0], v["delta"]["shortfall"][0], places=12)
            f = np.load(new / "two_T1_E_0of1.npz"), np.load(new / "two_FLAIR_E_0of1.npz")
            hand = np.median((f[0]["bias"][:, 0, 0] + f[1]["bias"][:, 0, 0]) / 2)
            self.assertEqual(str(f[0]["names"][0]), B.LESION)
            self.assertAlmostEqual(d["settings"]["lesion load, one scan"]["each"]["E"]["found"][0], hand, places=12)
            one = d["settings"]["lesion load, both scans"]
            with np.load(parts / "best_both_E.npz") as b:  # the same measure read among all the others
                self.assertAlmostEqual(one["each"]["E"]["clean"][0], np.median(b["clean"][:, 0, list(b["names"]).index(B.LESION)]), places=9)
            x = dict(np.load(parts / "two_T1_R.npz"))
            np.savez(parts / "two_T1_R.npz", **{**x, "unread": x["unread"] + 2.1e-3})
            W.join(a)
            self.assertFalse(W.rule(a.out, adni / "bad.txt"))
            self.assertNotIn("shortfall", (adni / "bad.txt").read_text())


if __name__ == "__main__":
    unittest.main()
