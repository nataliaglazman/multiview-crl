"""Tests of second337.py on made-up people (stage 318's), with codes planted so that the answer is known.   bash run_tests.sh"""
import contextlib
import io
import json
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import both304 as B
import pairs328 as P
import second337 as S
import world318 as X

WORKERS, N = 8, X.N["train"]


def code(seed, noise, lacks, units=48):
    """(2, people, units). lacks: the factors that T1 lacks and that FLAIR lacks."""
    r = np.random.default_rng(seed)
    see = lambda miss: X.Z * np.array([j not in miss for j in range(6)])
    return np.stack([np.tanh(see(m) @ r.standard_normal((6, units)) * .7) + noise * r.standard_normal((430, units)) for m in lacks])


def reps(kind, world):
    """Contrastive codes hold everything in both scans. In the world "scan" each scan's autoencoder code lacks factors that the other holds, the same ones in every run;
    in "copy" its codes hold everything but are noisy."""
    base = 1000 * S.KINDS.index(kind)
    auto = kind[0] == "P"
    lacks, noise = (((0, 3), (1, 2)), .3) if auto and world == "scan" else (((), ()), 3.0 if auto else .3)
    out = {}
    for s in S.RUNS:
        x = code(base + int(s), noise, lacks)
        out[f"{kind}_s{s}"] = ("code", 48, None, x[:, :N], x[:, N:])
    return out


def part(job):
    root, world, which, kind, how, chunk = job
    flags = [y for f in B.FLAGS for y in (f, "none")]
    out = Path(root) / which / f"bias_{kind}_{how}_{chunk.replace('/', 'of')}.npz"
    module, name = (S, "--combo") if which == "new" else (P, "--how")
    with mock.patch.object(P, "load", lambda _, k: (reps(k, world), X.PEOPLE)), contextlib.redirect_stdout(io.StringIO()), \
            mock.patch.object(sys, "argv", ["x", "bias", str(out), "--kind", kind, name, how, "--chunk", chunk, "--measures", str(Path(root) / "measures.json"), *flags]):
        module.main()


def whole(root, world):
    root = Path(root)
    for f in ("new", "old"):
        (root / f).mkdir()
    (root / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in X.BEST]}))
    jobs = [(root, world, "new", *x) for x in S.PARTS] + [(root, world, "old", k, h, f"{i}/6") for k in S.KINDS for h in ("T1", "FLAIR", "side") for i in range(6)]
    with X.tables(), multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        pool.map(part, jobs, chunksize=4)
    j = P.WAYS.index(P.GENTLE)
    said = {}
    for k in S.KINDS:
        for h in ("T1", "FLAIR", "side"):
            rows = S.Q.load_parts(root / "old", f"bias_{k}_{h}")
            said[f"{k}; {h}"] = {"bias": {P.GENTLE: S.ends(S.middle(np.mean([rows[m]["bias"][:, j] for m in X.BEST], 0)))}}
    (root / "result328.json").write_text(json.dumps({"codes": said}))
    return root


def read(root):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        S.join(mock.Mock(out=root / "result.json", parts=root / "new", parts328=root / "old", result328=root / "result328.json", measures=root / "measures.json"))
        ok = S.rule(root / "result.json", root / "rule.txt")
    return ok, (root / "rule.txt").read_text(), json.loads((root / "result.json").read_text())


class Small(unittest.TestCase):
    def test_words(self):
        v = lambda d, lo, hi, *each: {"mean": [d, lo, hi], "each": each}
        self.assertEqual([S.word(x) for x in (v(.01, .001, .02, .001, .02), v(.03, -.001, .05, .01, .04), v(.03, .01, .05, -.001, .04), v(.005, .001, .009, .001, .009), v(-.02, -.03, -.01, -.03, -.01), v(.005, -.001, .011, .0, .01))],
                         ["yes", "unclear", "unclear", "no", "no", "unclear"])
        yes, no, dim = v(.02, .01, .03, .01), v(0, -.001, .001, 0), v(.005, -.001, .02, 0)
        self.assertEqual([S.two_words({"copy gain": a, "new-scan gain": b}, S.CATCH) for a, b in ((no, yes), (yes, no), (yes, yes), (no, no), (dim, yes))],
                         ["from the second scan itself", "from having any second code", "both", "not settled", "not settled"])

    def test_parts_and_pairs(self):
        self.assertEqual((len(S.PARTS), len(set(S.PARTS))), (289, 289))
        self.assertEqual(sorted(i for p in S.PAIRS for i in p), [0, 0, 1, 1, 2, 2])
        r = reps("P1", "scan")
        a, b = r["P1_s42"], r["P1_s1"]
        got = dict(S.joined(r, "T1FL"))["P1_s42+P1_s1"]
        self.assertTrue(np.array_equal(got, np.hstack([np.concatenate([a[3][0], a[4][0]]), np.concatenate([b[3][1], b[4][1]])])))
        self.assertTrue(np.array_equal(dict(S.joined(r, "same"))["P1_s42"], B.block(a, "both")))

    def test_gains_add_up(self):
        x = np.random.default_rng(0).random((3, 3, 5))
        g = S.gains(*x)
        self.assertTrue(np.allclose(g["copy gain"] + g["new-scan gain"], g["whole gain"]))


class Whole(unittest.TestCase):
    def test_planted(self):
        for world, more, less in (("scan", "new-scan gain", "copy gain"), ("copy", "copy gain", "new-scan gain")):
            with self.subTest(world), tempfile.TemporaryDirectory() as tmp:
                root = whole(tmp, world)
                ok, text, d = read(root)
                self.assertTrue(ok, text)
                v = d["catch-up"]["bias; 512; partner's step; 84 measures"]
                print(world, {k: [round(y, 3) for y in x["mean"]] for k, x in v.items()}, S.two_words(v, S.CATCH), file=sys.stderr)
                self.assertEqual(S.word(v[more]), "yes", text)
                self.assertGreater(v[more]["mean"][0], 2 * abs(v[less]["mean"][0]))
                if world == "scan":  # each gate stops the reading
                    for name, key in ((root / "new/bias_P64_T1T1_3of6.npz", "price"), (root / "new/bias_R1_same_0of6.npz", "bias"), (root / "old/bias_P1_T1_0of6.npz", "bias")):
                        x = dict(np.load(name))
                        np.savez(name, **{**x, key: x[key] + 1e-6})
                        ok, text, _ = read(root)
                        self.assertFalse(ok, name)
                        self.assertNotIn("RULE", text)
                        np.savez(name, **x)


if __name__ == "__main__":
    unittest.main()
