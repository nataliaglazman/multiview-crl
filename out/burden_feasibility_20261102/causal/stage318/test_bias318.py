"""Tests of bias318.py on made-up people (world318.py). Run side by side: python -m unittest test_bias318.Pieces | .Better | .Same"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import world318 as X
import bias304 as F
import bias318 as M
import both304 as B
import score281 as S
import score305 as P

HERE = Path(__file__).resolve().parent
FLAGS = [y for f in B.FLAGS if f != "--adni" for y in (f, "none")]


def run(adni, only=None):
    """This stage's parts by its own command line, then its join: (parts folder, join's arguments)."""
    parts = adni / "stage318" / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for s, h, c in M.JOBS:
        n = 2 if s == "best" else 1
        for i in range(n):
            argv = ["bias318.py", "part", str(parts / f"{s}_{h}_{c}_{i}of{n}.npz"), "--set", s, "--how", h, "--code", c, "--measures", str(adni / "measures.json"),
                    "--chunk", f"{i}/{n}", "--adni", str(adni), *FLAGS]
            keep = F.load, F.reader
            with mock.patch.object(sys, "argv", argv):
                M.main()
            F.load, F.reader = keep
    return parts, SimpleNamespace(out=adni / "o.json", parts=parts, parts304=adni / "stage304/bias/parts", ref304=adni / "stage304/bias/result.json",
                                  ref305=adni / "stage305/score.json", measures=adni / "measures.json")


class Pieces(unittest.TestCase):
    def test_words(self):
        down, up = [-.01] * 9, [.01] * 9
        for want, x in (("the regional code leaves less bias", (-.06, -.1, -.001, down)), ("no clear difference", (-.059, -.1, -.001, down)), ("no clear difference", (-.1, -.2, .001, down)),
                        ("no clear difference", (-.1, -.2, -.05, down[:8] + [.001])), ("the regional code leaves more bias", (.06, .001, .1, up)), ("no clear difference", (.059, .001, .1, up)),
                        ("no clear difference", (.1, -.001, .2, up)), ("no clear difference", (0., -.03, .03, [0.] * 9))):
            self.assertEqual(M.word(*x), want, x)

    def test_gates(self):
        g = {"same studies": 1e-12, "stage 304's numbers": 1e-7, "stage 305's reads": .0019}
        self.assertTrue(M.passed(g))
        self.assertFalse(M.passed({**g, "stage 304's numbers": 2e-6})), self.assertFalse(M.passed({**g, "stage 305's reads": .0021})), self.assertFalse(M.passed({**g, "same studies": 1e-7}))

    def test_codes_and_people(self):
        """The files stage 305 writes are found by their real names, with their people checked against R_stop's."""
        with tempfile.TemporaryDirectory() as tmp:
            adni = Path(tmp) / "adni"
            whole, regional, _ = X.codes("better")
            path = S.code_paths(adni)[0]["Rstop_s42"]
            X.write(path.parent, path.stem, whole[42])
            for s in S.SEEDS:
                X.write(adni / "stage305/joined", f"R512_s{s}", regional[s])
            reps, ids, labels = M.load(SimpleNamespace(adni=str(adni), code="E"))
            self.assertEqual(labels, ["R512_s42", "R512_s1", "R512_s2"])
            for s in S.SEEDS:
                np.testing.assert_allclose(B.block(reps[f"R512_s{s}"], "both"), np.hstack(list(regional[s])), atol=1e-6)
            np.testing.assert_array_equal(np.concatenate(ids), np.concatenate(X.PEOPLE))
            with mock.patch.dict(X.IDS, train=X.IDS["train"][::-1]):
                X.write(adni / "stage305/joined", "R512_s1", regional[1])
            with self.assertRaises(SystemExit):
                M.load(SimpleNamespace(adni=str(adni), code="K"))

    def test_same_jobs_as_the_script(self):
        """The job script starts every part once."""
        text = (HERE / "job_s318.sh").read_text()
        body = text[text.index("# the parts"): text.index("# end of the parts")]
        import subprocess
        out = subprocess.run(["bash", "-c", body + "\nparts"], capture_output=True, text=True, check=True).stdout.split("\n")
        rows = [r.split() for r in out if r]
        self.assertEqual({tuple(r[:3]) for r in rows}, set(M.JOBS))
        for j in M.JOBS:
            mine = [r for r in rows if tuple(r[:3]) == j]
            self.assertEqual([int(r[3]) for r in mine], list(range(int(mine[0][4]))), j)


class Better(unittest.TestCase):
    def test_a_code_that_holds_more_of_the_lesion(self):
        with tempfile.TemporaryDirectory() as tmp, X.tables():
            adni = X.make(tmp, "better")
            parts, a = run(adni)
            M.join(a)
            self.assertTrue(M.rule(a.out, adni / "r.txt"))
            text, d = (adni / "r.txt").read_text(), json.loads(a.out.read_text())
            for w in ("GATES PASS", "both scans (the main answer): regional", "THE REGIONAL CODE LEAVES LESS BIAS", "RULE B", "RULE C"):
                self.assertIn(w, text)
            e = [np.load(parts / f"best_both_E_{i}of2.npz") for i in (0, 1)]
            lesion = next(x["bias"][:, :, list(x["names"]).index(B.LESION)] for x in e if B.LESION in x["names"])
            old = np.load(a.parts304 / "best_both_R_0of1.npz")
            whole = old["bias"][:, :, list(old["names"]).index(B.LESION)]
            b = d["between"][f"both {B.LESION} R"]
            hand = np.median(lesion, 0) - np.median(whole, 0)
            np.testing.assert_allclose(b["delta"], [hand[0], *np.percentile(hand[1:], [2.5, 97.5])], atol=1e-12)
            self.assertAlmostEqual(max(b["pairs"]), (lesion[:, 0].max() - whole[:, 0].min()), places=12)
            one = lambda f, k: (np.load(f("T1"))["bias"][:, :, k] + np.load(f("FLAIR"))["bias"][:, :, k]) / 2
            hand = np.median(one(lambda h: parts / f"two_{h}_E_0of1.npz", 0), 0) - np.median(one(lambda h: a.parts304 / f"two_{h}_R_0of1.npz", 0), 0)
            self.assertAlmostEqual(d["between"][f"one {B.LESION} R"]["delta"][0], hand[0], places=12)
            for name, change in ((a.ref305, lambda v: v["anatomy"]["tables"]["whole"]["per_measure"]["R512"].__setitem__(3, v["anatomy"]["tables"]["whole"]["per_measure"]["R512"][3] + .0021)),
                                 (a.ref304, lambda v: v["codes"]["best both R"][B.LESION]["bias"].__setitem__(1, v["codes"]["best both R"][B.LESION]["bias"][1] + 1e-5))):
                good = Path(name).read_text()
                bad = json.loads(good)
                change(bad)
                Path(name).write_text(json.dumps(bad))
                M.join(a)
                self.assertFalse(M.rule(a.out, adni / "bad.txt"))
                self.assertNotIn("RULE", (adni / "bad.txt").read_text())
                Path(name).write_text(good)
            f = parts / "two_T1_E_0of1.npz"
            x = dict(np.load(f))
            np.savez(f, **{**x, "price": x["price"] + 1e-6})  # other studies: a small change fails the gate, a real one stops the join
            M.join(a)
            self.assertFalse(M.rule(a.out, adni / "bad.txt"))
            np.savez(f, **{**x, "price": x["price"] + 1e-3})
            with self.assertRaises(AssertionError):
                M.join(a)
            f.unlink()  # a part is missing
            with self.assertRaises(AssertionError):
                M.join(a)


class Same(unittest.TestCase):
    def test_the_whole_brain_code_against_itself(self):
        """R_stop's own codes in the regional files: every difference is 0, so both sides meet the same studies, folds, reader and resamples."""
        with tempfile.TemporaryDirectory() as tmp, X.tables():
            adni = X.make(tmp, "same")
            _, a = run(adni)
            M.join(a)
            self.assertTrue(M.rule(a.out, adni / "r.txt"))
            d = json.loads(a.out.read_text())
            for k, b in d["between"].items():
                if k.endswith(" R"):
                    np.testing.assert_allclose(b["delta"], 0, atol=1e-9, err_msg=k)
            np.testing.assert_allclose(d["average"]["R"]["delta"], 0, atol=1e-9)
            self.assertEqual((adni / "r.txt").read_text().count("NO CLEAR DIFFERENCE"), 2)


if __name__ == "__main__":
    unittest.main()
