"""Tests of one323.py on made-up people (world323c.py).   python -m unittest test_one323"""
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import world323c as Y
import check323c
import one323 as O


class Whole(unittest.TestCase):
    def test_from_the_files_to_the_words(self):
        self.assertEqual((len(O.PARTS), len({x[1:] for x in O.PARTS})), (96, 96))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(O.M, "CONTROL", .08):  # six measures and ten studies are noisier
            adni = Y.make(tmp)
            new, one, two = adni / "stage323c" / "parts", adni / "stage323" / "parts", adni / "stage323b" / "parts"
            new.mkdir(parents=True)
            Y.parts([(script, new / f"{O.stem(s, h, c)}_{i.replace('/', 'of')}.npz", s, h, c, i, adni) for script, s, h, c, i in O.PARTS])
            a = SimpleNamespace(out=adni / "o.json", parts=new, parts1=one, parts2=two)
            O.join(a)
            self.assertTrue(O.rule(a.out, adni / "r.txt"))
            text, d = (adni / "r.txt").read_text(), json.loads(a.out.read_text())
            self.assertEqual(text.count("PASSES"), 2)
            self.assertLess(check323c.main(a.out, new, one, two), 1e-12)
            self.assertLess(max(d["gate"].values()), 1e-9)
            a.out.write_text(json.dumps({**d, "control": {**d["control"], "FLAIR": {**d["control"]["FLAIR"], "a tenth": d["control"]["FLAIR"]["nothing adjusted"] - .09}}}))
            self.assertFalse(O.rule(a.out, adni / "blind.txt"))
            self.assertNotIn("THE RULE", (adni / "blind.txt").read_text())
            for name, key, by in ((one / "two_T1_E_0_0of1.npz", "bias", 2.1e-3), (two / "two_FLAIR_Praw_0of1.npz", "unread", 2.1e-3), (new / "best_FLAIR_W_3of6.npz", "price", 1e-6)):  # changed numbers
                x = dict(np.load(name))
                np.savez(name, **{**x, key: x[key] + by})
                O.join(a)
                self.assertFalse(O.rule(a.out, adni / "bad.txt"))
                self.assertNotIn("THE RULE", (adni / "bad.txt").read_text())
                np.savez(name, **x)


if __name__ == "__main__":
    unittest.main()
