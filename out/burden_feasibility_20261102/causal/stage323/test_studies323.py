"""Tests of studies323.py on made-up people (world323d.py).   python -m unittest test_studies323"""
import json
import tempfile
import unittest
import zlib
from types import SimpleNamespace
from unittest import mock

import numpy as np

import world323d as Y
import check323d
import studies323 as D


class Studies(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(1)
        self.z = D.unit(r.standard_normal((982, 3)) @ r.standard_normal((3, 30)) * .6 + r.standard_normal((982, 30)))
        self.names = [f"m{j}" for j in range(30)]

    def test_what_drives_each_kind(self):
        for j, name in enumerate(self.names):
            five, u, v = D.several(self.z, j, name)
            self.assertTrue(five[0] == j and len(set(five)) == 5 and max(five) < 30)
            fit = lambda s: np.linalg.lstsq(self.z[:, five], s, rcond=None)[0]
            self.assertTrue(np.array_equal(np.sign(fit(u)), np.sign(fit(v))))  # the same measures, each in the same direction
            np.testing.assert_allclose(self.z[:, five] @ fit(u), u, atol=1e-9)
            np.testing.assert_allclose([u.std(), v.std(), u.mean(), v.mean()], [1, 1, 0, 0], atol=1e-12)
            self.assertGreaterEqual(np.corrcoef(u, v)[0, 1], .5)
            self.assertGreater(np.abs(u - v).max(), .05)
            t = D.beyond(self.z[:, j], name)
            self.assertEqual((t > 0).sum(), 245)  # a quarter of 982
            m = self.z[:, j]
            self.assertTrue(m[t > 0].min() >= m[t < 0].max() or m[t > 0].max() <= m[t < 0].min())
        up = [self.z[D.beyond(self.z[:, j], n) > 0, j].mean() > 0 for j, n in enumerate(self.names)]
        self.assertTrue(5 < sum(up) < 25)

    def test_the_drawn_studies(self):
        a, y = D.draw(self.z[:, 0], self.z[:, 0], [304, zlib.crc32(b"m0")], 7)
        for mine, theirs in zip((a, y), D.F.studies(self.z[:, 0], "m0", 7)):
            np.testing.assert_array_equal(mine, theirs)
        d = D.studies(self.z, self.names, 0)
        self.assertEqual({k: v[1].shape for k, v in d.items()}, {"several": (982, 50), "cut-off": (982, 50), "small": (982, 100)})
        five, u, v = D.several(self.z, 0, "m0")
        a, y = d["several"][1:]
        slope = np.linalg.lstsq(np.c_[a.ravel(), np.repeat(v, 50), np.ones(a.size)], y.ravel(), rcond=None)[0]
        np.testing.assert_allclose(slope, [1, 1, 0], atol=.03)  # the true effect is 1
        self.assertTrue(a[u > 1].mean() > .65 and a[u < -1].mean() < .35)

    def test_words(self):
        for sign, word in ((1, "still ahead"), (-1, "behind")):
            for delta, pairs, seen in (((.1, .01, .2), [.1], True), ((.02, .01, .2), [.1], True), ((.019, .01, .2), [.1], False), ((.1, -.01, .2), [.1], False), ((.1, .01, .2), [.1, -.1], False)):
                x, y = [sign * v for v in delta], [sign * v for v in pairs]
                x = x if sign > 0 else [x[0], x[2], x[1]]
                for says in (D.word(x, y), check323d.side(x, y)):
                    self.assertEqual(says, word if seen else "not shown")


class Whole(unittest.TestCase):
    def test_from_the_files_to_the_words(self):
        self.assertEqual((len(D.PARTS), len(set(D.PARTS))), (150, 150))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D.M, "CONTROL", .3), mock.patch.object(D, "KNOWN", .5):  # six measures and ten studies are noisier
            adni = Y.make(tmp)
            new, saved = adni / "stage323d" / "parts", [adni / s / "parts" for s in ("stage323", "stage323b", "stage323c")]
            new.mkdir(parents=True)
            Y.parts([(new / f"{h}_{c}_{i.replace('/', 'of')}.npz", h, c, i, adni) for h, c, i in D.PARTS])
            a = SimpleNamespace(out=adni / "o.json", parts=new, parts1=saved[0], parts2=saved[1], parts3=saved[2])
            D.join(a)
            self.assertTrue(D.rule(a.out, adni / "r.txt"))
            text, d = (adni / "r.txt").read_text(), json.loads(a.out.read_text())
            self.assertEqual((text.count("PASSES"), text.count(": read\n"), text.count("NOT READ")), (1, 3, 0))
            self.assertLess(max(d["gate"].values()), 1e-9)
            self.assertLess(check323d.main(a.out, new, *saved), 1e-12)
            for change, says in ((("control", "small", "both"), "small"), (("true", "cut-off"), "cut-off")):  # that kind is not read, the others are
                bad = json.loads(json.dumps(d))
                x = bad
                for key in change:
                    x = x[key]
                x["a tenth"] = 2.5
                a.out.write_text(json.dumps(bad))
                self.assertTrue(D.rule(a.out, adni / "part.txt"))
                part = (adni / "part.txt").read_text()
                self.assertNotIn("ahead in all three", part)
                self.assertTrue(all(says in line for line in part.splitlines() if "NOT READ" in line) and part.count("NOT READ") == 7)
            for name, key, by in ((saved[0] / "best_both_E_0_0of6.npz", "bias", 2.1e-3), (saved[1] / "best_both_W_0of6.npz", "unread", 2.1e-3), (saved[2] / "best_FLAIR_A_2of6.npz", "bias", 2.1e-3),
                                  (new / "T1_P_3of6.npz", "small price", 1e-6)):  # a changed number stops the reading
                x = dict(np.load(name))
                np.savez(name, **{**x, key: x[key] + by})
                D.join(a)
                self.assertFalse(D.rule(a.out, adni / "bad.txt"))
                self.assertNotIn("RULE", (adni / "bad.txt").read_text())
                np.savez(name, **x)


if __name__ == "__main__":
    unittest.main()
