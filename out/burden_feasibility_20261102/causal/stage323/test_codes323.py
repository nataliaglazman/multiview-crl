"""Tests of codes323.py on made-up people (world323b.py). Run side by side: python -m unittest test_codes323.Pieces | .Whole"""
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import world318 as X
import world323b as Y
import both304 as B
import code_to_code as T
import check323b
import codes323 as M


class Pieces(unittest.TestCase):
    def test_words(self):
        w = lambda x, p, line=.06: M.word({"delta": x, "pairs": p}, line)
        self.assertEqual([w([.06, .01, .1], [.01, .1]), w([.059, .01, .1], [.01, .1]), w([.07, -.001, .1], [.01, .1]), w([.07, .01, .1], [-.001, .1]), w([-.06, -.1, -.01], [-.1, -.01]),
                          w([-.07, -.1, .001], [-.1, -.01]), w([.02, .01, .03], [.01, .03], .02), w([.019, .01, .03], [.01, .03], .02)],
                         ["more bias", "no clear difference", "no clear difference", "no clear difference", "less bias", "no clear difference", "more bias", "no clear difference"])

    def test_natural(self):
        """The rotation keeps every distance between people, makes a block's columns equally large, works block by block, and survives the reader's scaling."""
        r = np.random.default_rng(0)
        x = np.linalg.qr(r.standard_normal((400, 64)) - 0)[0]
        x = (x - x.mean(0)) @ np.linalg.svd(x - x.mean(0), full_matrices=False)[2].T * np.tile(np.arange(1, 33.) ** -1, 2) * 20
        self.assertIs(M.natural(x, 0), x)
        got = M.natural(x, 32)
        np.testing.assert_allclose(got @ got.T, x @ x.T, atol=1e-9)
        np.testing.assert_allclose(M.natural(np.c_[x[:, :32], 0 * x[:, 32:]], 32)[:, :32], got[:, :32], atol=1e-12)
        y = (r.standard_normal((400, 32)) * np.arange(1, 33.) ** -1)
        y = (y - y.mean(0)) @ np.linalg.svd(y - y.mean(0), full_matrices=False)[2].T
        turned = M.natural(y, 32)
        np.testing.assert_allclose(turned.std(0), np.sqrt((y.std(0) ** 2).mean()), rtol=1e-9)
        a, b = (np.linalg.svd(T.standardize(v, v)[0], compute_uv=False) for v in (turned, y))
        want = np.sort(y.std(0))[::-1]
        np.testing.assert_allclose(a / a[0], want / want[0], rtol=1e-9)  # still in proportion
        np.testing.assert_allclose(b / b[0], 1, rtol=1e-9)  # as stored, the reader makes them all alike

    def test_parts(self):
        self.assertEqual((len(M.PARTS), len({"_".join(x) for x in M.PARTS})), (54, 54))
        self.assertEqual({c for _, _, c, _ in M.PARTS}, set(M.CODES))


class Whole(unittest.TestCase):
    def test_from_the_files_to_the_words(self):
        with tempfile.TemporaryDirectory() as tmp, X.tables(), mock.patch.object(M.M, "CONTROL", .06):  # six measures and ten studies are noisier
            adni = Y.make(tmp)
            parts, one, old = adni / "stage323b" / "parts", adni / "stage323" / "parts", adni / "stage304/bias/parts"
            parts.mkdir(parents=True)
            flags = [y for f in B.FLAGS if f != "--adni" for y in (f, "none")]
            for s, h, c, chunk in M.PARTS:
                with mock.patch.object(sys, "argv", ["codes323.py", "part", str(parts / f"{s}_{h}_{c}_{chunk.replace('/', 'of')}.npz"), "--set", s, "--how", h, "--code", c, "--chunk", chunk,
                                                     "--measures", str(adni / "measures.json"), "--adni", str(adni), *flags]):
                    M.main()
            a = SimpleNamespace(out=adni / "o.json", parts=parts, parts1=one, parts304=old)
            M.join(a)
            self.assertTrue(M.rule(a.out, adni / "r.txt"))
            text, d = (adni / "r.txt").read_text(), json.loads(a.out.read_text())
            self.assertEqual(text.count("PASSES"), 2)
            self.assertLess(check323b.main(a.out, parts, one, old), 1e-12)
            self.assertLess(max(d["gate"].values()), 1e-9)
            self.assertGreater(d["stage 317"]["W"]["gain"][0], .02)  # weak components that hold nothing: natural proportions read better
            self.assertLess(d["stage 317"]["P"]["gain"][0], 0)  # weak components that hold as much as the strong: equal sizes do
            self.assertEqual([d["pairs"][f"{n}; 84 measures, both scans; as now"]["code"] for n in "123"], ["A", "W", "Praw"])
            a.out.write_text(json.dumps({**d, "control": {**d["control"], "a tenth": d["control"]["nothing adjusted"] + .07}}))
            self.assertFalse(M.rule(a.out, adni / "blind.txt"))
            self.assertNotIn("THE RULE", (adni / "blind.txt").read_text())
            for name in ("two_T1_A_0of1.npz", "two_FLAIR_image_0of1.npz"):  # a changed saved number of either code
                x = dict(np.load(old / name))
                np.savez(old / name, **{**x, "bias": x["bias"] + 2.1e-3})
                M.join(a)
                self.assertFalse(M.rule(a.out, adni / "bad.txt"))
                self.assertNotIn("THE RULE", (adni / "bad.txt").read_text())
                np.savez(old / name, **x)


if __name__ == "__main__":
    unittest.main()
