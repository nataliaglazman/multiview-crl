"""Tests of pairs328.py on made-up people (world328.py).   python -m unittest test_pairs328"""
import contextlib
import importlib
import io
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import both304 as B
import check328
import world318 as X
import world328 as Y

HERE = Path(__file__).resolve().parent
NOW = {}  # the module under test, for the forked workers


def module(root):
    """pairs328.py from a folder that holds the made-up lists, as the job runs it."""
    shutil.copy(HERE / "pairs328.py", Path(root) / "pairs328.py")
    sys.modules.pop("pairs328", None)
    sys.path.insert(0, str(root))
    try:
        return importlib.import_module("pairs328")
    finally:
        sys.path.remove(str(root))


def part(job):
    root, cmd, kind, how, chunk = job
    out = Path(root) / "parts" / f"{cmd}_{kind}_{how}_{chunk.replace('/', 'of')}.npz"
    flags = [y for f in B.FLAGS if f != "--adni" for y in (f, "none")]
    with mock.patch.object(sys, "argv", ["pairs328.py", cmd, str(out), "--kind", kind, "--how", how, "--chunk", chunk, "--measures", str(Path(root) / "measures.json"), "--adni", str(Path(root) / "adni"), *flags]), \
            contextlib.redirect_stdout(io.StringIO()):
        NOW["P"].main()


class Words(unittest.TestCase):
    def test_borders(self):
        import pairs328 as P

        v = lambda d, lo, hi, a, b: {"delta": [d, lo, hi], "pairs": [a, b]}
        self.assertEqual(P.word(v(.02, .001, .04, .001, .03), .02), "less bias")
        for x in (v(.019, .001, .04, .001, .03), v(.03, -.001, .04, .001, .03), v(.03, .01, .04, -.001, .03)):
            self.assertEqual(P.word(x, .02), "no clear difference")
        self.assertEqual(P.word(v(-.02, -.04, -.001, -.03, -.001), .02), "more bias")
        self.assertEqual([P.word_read({"lead": x}) for x in ([.01, .001, .02], [.01, -.001, .02], [.009, .001, .02], [-.01, -.02, -.001])], ["yes", "not clear", "not clear", "no, the autoencoder leads there"])
        self.assertEqual(P.final("less bias", "less bias"), "less bias")
        self.assertTrue(P.final("less bias", "no clear difference").startswith("depends on the step"))

    def test_lists(self):
        import pairs328 as P

        self.assertEqual((len(P.PARTS), len(set(P.PARTS))), (311, 311))
        self.assertEqual({k: len(v) for k, v in P.FILES.items()}, {k: 3 for k in Y.KINDS})
        self.assertEqual((len(P.SETS["average"]), *(len(P.SETS[t]) for t in P.THIRDS)), (192, 64, 64, 64))
        self.assertEqual({v["units"] for k in ("R64", "P64", "P64t") for v in P.FILES[k].values()}, {64})
        for w, (c, a, t) in P.PAIR.items():  # the second reading is at the partner's step, in the same run
            for s in ("42", "1", "2"):
                self.assertEqual((P.FILES[t][s]["step"], P.FILES[a][s]["units"], P.FILES[t][s]["file"].split("_step")[0]), (P.FILES[c][s]["step"], w, P.FILES[a][s]["file"].split("_step")[0]))

    def test_averaged_code_is_stage_313s(self):
        import pairs328 as P
        import score313

        r = Y.rep(Y.code("P1", 42, "better"))
        theirs = score313.averaged(r)
        self.assertLess(np.abs(P.averaged(r) - np.concatenate([theirs[3][0], theirs[4][0]])).max(), 1e-12)


class Whole(unittest.TestCase):
    def test_from_the_files_to_the_words(self):
        with tempfile.TemporaryDirectory() as root:
            adni = Y.make(root, "better")
            P = NOW["P"] = module(root)
            (Path(root) / "parts").mkdir()
            with X.tables(), multiprocessing.get_context("fork").Pool(int(os.environ.get("WORKERS", 4))) as pool:
                pool.map(part, [(root, *x) for x in P.PARTS], chunksize=2)
            out, parts = Path(root) / "result.json", Path(root) / "parts"
            join = lambda: P.join(mock.Mock(out=out, parts=parts, measures=Path(root) / "measures.json", adni=adni))
            with mock.patch.object(P.M, "CONTROL", .1):  # six measures and ten studies are noisier
                join()
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    self.assertTrue(P.rule(out, Path(root) / "rule.txt"))
                    gap = check328.main(out, parts, adni, Path(root) / "measures.json", Path(root) / "sets328.json")
                text = buffer.getvalue()
                self.assertLess(gap, 1e-12)
                self.assertIn("RULE 3", text)
                self.assertEqual(text.split("THE CONTRASTIVE LOSS: ")[3].split("\n")[0], "LESS BIAS", text)  # lesion load, one scan: the factor that only the contrastive codes hold
                d = json.loads(out.read_text())
                self.assertLess(max(d["gate"].values()), 1e-9)
                self.assertAlmostEqual(sum(v["share"] for k, v in d["reads"].items() if k.startswith("512; both scans; own stop; ") and k.split("; ")[3] in P.SETS["types"]), 1, places=9)
                # anything that strays stops the reading
                for name, key, by in ((adni / "stage313/score/parts/read_R1_T1.npz", "r2", 2.1e-3), (adni / "stage323c/parts/best_T1_R_0_0of6.npz", "bias", 2.1e-3), (parts / "bias_P64_side_3of6.npz", "price", 1e-6),
                                      (parts / "own_R1_average_0of1.npz", "r2", 2.1e-3), *((parts / f"bias_X_average_{i}of6.npz", "bias", -.4) for i in (0,))):
                    x = dict(np.load(name))
                    np.savez(name, **{**x, key: x[key] + by * (6 if key == "bias" and by < 0 else 1)})
                    with contextlib.redirect_stdout(io.StringIO()):
                        join()
                        self.assertFalse(P.rule(out, Path(root) / "bad.txt"), name.name)
                    self.assertNotIn("RULE 1", (Path(root) / "bad.txt").read_text())
                    np.savez(name, **x)


if __name__ == "__main__":
    unittest.main()
