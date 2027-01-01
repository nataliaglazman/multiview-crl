"""Tests of widths347.py on made-up people (stage 318's world318.py): six measures, ten studies, two folds. No real data.   bash run_tests.sh"""
import contextlib
import hashlib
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

import world318 as X

HERE = Path(__file__).resolve().parent
UNITS = {512: 48, 256: 32, 128: 24, 64: 16, 32: 12, 16: 8, 8: 4}
NOW = {}


def code(kind, s):
    """Narrow contrastive codes (8, 16) lack two factors; the others hold all six."""
    w = int(kind[1:])
    return X.code(1000 * w + int(s) + (kind[0] == "A"), .6, UNITS[w], hides=(1, 3) if kind in ("C16", "C8") else ())


def make(root):
    files = {}
    for w in UNITS:
        for f in "CA":
            for i, s in enumerate(("42", "1", "2")):
                p = Path(root) / "adni" / "codes" / f"{f}{w}_s{s}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                x = code(f"{f}{w}", s)
                np.savez(p, code_train=x[:, :250], code_val=x[:, 250:350], code_test=x[:, 350:], **{f"ids_{k}": v for k, v in X.IDS.items()}, **({"meta": json.dumps({"step": 100 + i})} if f == "C" else {}))
                files.setdefault(f"{f}{w}", {})[s] = {"file": f"codes/{p.name}", "sha": hashlib.sha256(p.read_bytes()).hexdigest()[:12], "units": UNITS[w], "want_step": 100 + i if f == "C" else None}
    (Path(root) / "codes347.json").write_text(json.dumps(files))
    (Path(root) / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in X.BEST]}))
    shutil.copy(HERE / "widths347.py", Path(root) / "widths347.py")
    sys.modules.pop("widths347", None)
    sys.path.insert(0, str(root))
    try:
        return importlib.import_module("widths347")
    finally:
        sys.path.remove(str(root))


def part(job):
    root, kind, how, chunk = job
    W, out = NOW["W"], Path(root) / "parts" / f"{kind}_{how}_{chunk.replace('/', 'of')}.npz"
    flags = [y for f in W.B.FLAGS if f != "--adni" for y in (f, "none")]
    with mock.patch.object(sys, "argv", ["widths347.py", "bias", str(out), "--kind", kind, "--how", how, "--chunk", chunk, "--measures", f"{root}/measures.json", "--adni", f"{root}/adni", *flags]), contextlib.redirect_stdout(io.StringIO()):
        W.main()


class All(unittest.TestCase):
    def test_words(self):
        import widths347 as W

        v = lambda *x: {"delta": list(x)}
        self.assertEqual([W.word(v(*x)) for x in ((.02, .001, .04), (.02, -.001, .04), (.01, -.01, .019), (.01, -.01, .02), (-.03, -.05, -.01), (.03, .01, .05))], ["costs", "unresolved", "no cost", "unresolved", "no cost", "costs"])

    def test_lists(self):
        import widths347 as W

        self.assertEqual((len(W.PARTS), len(set(W.PARTS)), len(W.FILES)), (318, 318, 14))
        for k, v in W.FILES.items():
            self.assertEqual({x["units"] for x in v.values()}, {int(k[1:])})
            self.assertTrue(all(x["step"] == x["want_step"] for x in v.values()))
        self.assertEqual(len({x["sha"] for v in W.FILES.values() for x in v.values()}), 42)

    def test_whole(self):
        with tempfile.TemporaryDirectory() as root:
            W = NOW["W"] = make(root)
            root = Path(root)
            (root / "parts").mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                W.files_cmd(mock.Mock(adni=root / "adni"))
            with X.tables(), multiprocessing.get_context("fork").Pool(int(os.environ.get("WORKERS", 4))) as pool:
                pool.map(part, [(str(root), *x) for x in W.PARTS], chunksize=2)
            for (k, h), (folder, stem) in W.SAVED.items():  # the saved 512-unit parts, runs in another order
                (root / "adni" / folder / "parts").mkdir(parents=True, exist_ok=True)
                for i in range(6):
                    d = dict(np.load(root / "parts" / f"{k}_{h}_{i}of6.npz"))
                    np.savez(root / "adni" / folder / "parts" / f"{stem}_{i}of6.npz", **{**d, **{x: d[x][::-1] for x in ("bias", "unread", "spread")}})
            out = root / "result.json"

            def read():
                b = io.StringIO()
                with contextlib.redirect_stdout(b), mock.patch.object(W.M, "CONTROL", .15):
                    W.join(mock.Mock(out=out, parts=root / "parts", measures=root / "measures.json", adni=root / "adni"))
                    return W.rule(out, root / "rule.txt"), (root / "rule.txt").read_text()

            ok, text = read()
            self.assertTrue(ok, text)
            block = text.split("RULE B")[1].split("The same for")[0]
            for w in (16, 8):
                self.assertEqual([x.rsplit(": ")[-1] for x in block.splitlines() if f" {w:3d} units" in x], ["COSTS", "COSTS"], text)
            d = json.loads(out.read_text())
            # recount one number by hand
            get = lambda k: np.concatenate([np.load(root / "parts" / f"{k}_{h}_{i}of6.npz")["bias"][:, 2, 0] for h in ("T1", "FLAIR") for i in range(6)], 1).mean(1)
            self.assertAlmostEqual(d["against 512"]["contrastive; one scan; 8; a tenth"]["delta"][0], np.median(get("C8")) - np.median(get("C512")), places=12)
            for name, key, by in ((root / "adni/stage328/parts/bias_Rstop_average_2of6.npz", "bias", .0021), (root / "parts/A8_side_3of6.npz", "price", 1e-6)):
                x = dict(np.load(name))
                np.savez(name, **{**x, key: x[key] + by})
                bad, text = read()
                self.assertFalse(bad)
                self.assertNotIn("RULE B", text)
                np.savez(name, **x)


if __name__ == "__main__":
    unittest.main()
