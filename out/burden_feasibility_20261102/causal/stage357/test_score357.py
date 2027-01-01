"""Tests of score357.py on made-up people. No real data.   bash run_tests.sh"""
import contextlib
import csv
import io
import json
import multiprocessing
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import bank262
import score357 as Z

ID = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")
N = {"train": 200, "val": 70, "test": 90}
NOW = {}


def quiet(f, *a):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        return f(*a), b.getvalue()


def flat(n, d, units, noise, r):
    c, w = r.standard_normal((n, d)), r.standard_normal((d, units))
    return np.stack([c @ w + noise * r.standard_normal((n, units)) for _ in range(2)])


def world(root):
    """The cluster's adni/ layout: 360 people of whom every tenth is not kept, three near-twin pairs among the held-out ones, every code file, stage 262's result."""
    n = sum(N.values())
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(n)])
    cut = dict(zip(N, np.split(np.arange(n), np.cumsum(list(N.values()))[:-1])))
    for rel in (Z.X.MANIFEST, Z.X.ANCHORS):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
    scans = ["subject", "t1_file", "flair_file"]
    with open(root / Z.X.MANIFEST, "w", newline="") as f:
        csv.writer(f).writerows([[*scans, "excluded"], *([s, f"{s}_t1.nii.gz", f"{s}_fl.nii.gz", 0] for s in ids)])
    with open(root / Z.X.ANCHORS, "w", newline="") as f:
        csv.writer(f).writerows([[*scans, "pair_gap_days"], *([s, f"{s}_t1.nii.gz", f"{s}_fl.nii.gz", 400 if i % 10 == 9 else 3] for i, s in enumerate(ids))])
    keep, files, saved = set(ids[np.arange(n) % 10 != 9]), {}, {}
    for j, (kind, u) in enumerate([(f"{f}{w}", w) for f in "CAL" for w in Z.WIDTHS] + [(f"O{w}", w) for w in Z.OLD] + [("E512", 512)]):
        for s in Z.RUNS:
            r = np.random.default_rng([j, int(s)])
            x = flat(n, 18 if kind[0] in "OE" else 12 if u >= 128 else 6, u, .2, r)  # 18: no near-twins by chance
            for a, b in ((201, 221), (231, 281), (291, 331)):  # held-out near-twins
                x[:, b] = x[:, a] + 1e-3 * r.standard_normal((2, u))
            p = root / "codes" / f"{kind}_s{s}.npz"
            p.parent.mkdir(exist_ok=True)
            np.savez(p, **{f"code_{k}": x[:, i] for k, i in cut.items()}, **{f"ids_{k}": ids[i] for k, i in cut.items()})
            files.setdefault(kind, {})[s] = {"file": f"codes/{p.name}", "units": u, "step": None}
            if kind[0] in "OE":  # stage 262's own code writes the numbers the gate compares with
                m, where, kept, _ = bank262.bank_m(p, keep)
                saved[f"{'c' + kind[1:] if kind[0] == 'O' else kind}_s{s}"] = {"held_out": bank262.held_out(m, where, kept)}
    (root / "stage262").mkdir()
    (root / "stage262" / "bank.json").write_text(json.dumps({"codes": saved}))
    return files


class Words(unittest.TestCase):
    def test_rule_w(self):
        at = lambda a, b, c: {128: [a - .1, a, a + .1], 256: [b] * 3, 512: [c - .1, c, c + .1]}
        for want, x in (("stops growing", (20, 20, 22)), ("stops growing", (20, 24, 22)), ("unclear", (20, 24.25, 22)), ("unclear", (20, 20, 22.25)), ("unclear", (20, 22, 23.75)), ("keeps growing", (20, 22, 24)),
                        ("stops growing", (22, 20, 20)), ("unclear", (26, 22, 20))):
            self.assertEqual(Z.word_w(at(*x)), want, x)
        self.assertEqual(Z.word_w({128: [19, 20, 23], 256: [22] * 3, 512: [23, 25, 26]}), "unclear")  # one seed at 128 reaches 512's lowest
        self.assertEqual(Z.word_w({128: [19, 20, 22.9], 256: [22] * 3, 512: [23, 25, 26]}), "keeps growing")

    def test_rules_n_f(self):
        for want, a, b in (("same reading", [20, 22, 30], [10, 20, 21]), ("unclear", [22.25] * 3, [20] * 3), ("unclear", [23.75] * 3, [20] * 3), ("depends on the network", [24] * 3, [20] * 3),
                           ("depends on the network", [20] * 3, [24] * 3), ("unclear", [21, 25, 26], [19, 20, 21])):
            self.assertEqual(Z.word_n(a, b), want, (a, b))
        f = lambda x, y: {"t_1": [x] * 3, "t_2": [y] * 3}
        self.assertEqual([Z.word_f(f(*x), f(20, 20)) for x in ((21, 22), (24, 16), (24, 21), (23, 23))], ["same reading", "depends on the loss", "unclear", "unclear"])

    def test_rule_a(self):
        ok = {4: 4, 5: 5, 6: 5.5, 7: 0, 8: 0, 9: 0, 10: 6.5, 12: 6, 16: 8, 24: 7, 32: 7}
        self.assertEqual(Z.word_a(ok), "levels off at the true number")
        for w, v in ((12, 5.75), (32, 8.25), (6, 5.75), (4, 6)):
            self.assertEqual(Z.word_a({**ok, w: v}), "does not", (w, v))


class Estimator(unittest.TestCase):
    def test_known_dimension(self):
        for d in (2, 5, 10):
            z = flat(1500, d, 40, 0, np.random.default_rng(d))
            r = Z.readings(Z.X.standardize(z)[0])
            for k in ("t_m", "t_1", "t_2"):
                self.assertLess(abs(r[k] / d - 1), .2, (d, k, r[k]))
        self.assertNotIn("t_m", Z.readings(z, paired=False))

    def test_synth_list(self):
        c = Z.synth_codes()
        self.assertEqual((len(c), {w for w, _, _ in c.values()}), (67, {4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32}))


class PartB(unittest.TestCase):
    def test_whole(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            files, out = world(root), root / "twonn.json"
            with mock.patch.multiple(Z, files_347=lambda: {k: v for k, v in files.items() if k[0] in "CA"}, MORE={k: v for k, v in files.items() if k[0] not in "CA"}, HELD=144, SUBSETS=10, SUBSET=113):
                _, printed = quiet(Z.read, out, root)
                d = json.loads(out.read_text())
                ok, lines = Z.twonn_lines(d)
                self.assertTrue(ok, lines)
                self.assertEqual((d["people"], len(d["gate"]), len(d["codes"]), len(d["subsets"])), (141, 18, 27, 10))
                text = "\n".join(lines)
                self.assertIsNone(ID.search(out.read_text() + printed + text))
                for x in ("RULE W", "RULE N", "RULE F"):
                    self.assertIn(x, text)
                self.assertTrue(all("t_m" not in r for k, v in d["codes"].items() if k[0] == "A" for r in v.values()))
                # one number again by hand, by stage 107's plain-Python estimator
                with np.load(root / files["C128"]["1"]["file"]) as f:
                    keep = lambda k, off: np.array([(i + off) % 10 != 9 for i in range(N[k])])
                    a, b = f["code_train"][:, keep("train", 0)], np.concatenate([f["code_val"][:, keep("val", 0)], f["code_test"][:, keep("test", 0)]], 1)
                b = (b - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
                people = [i for i in range(200, 360) if i % 10 != 9]
                m = b.mean(0)[[j for j, i in enumerate(people) if i not in (221, 281, 331)]].tolist()
                self.assertAlmostEqual(Z.X.AP.twonn(Z.X.AP.distances(m), len(m), list(range(len(m)))), d["codes"]["C128"]["1"]["t_m"], places=6)
                # the gate
                bad = json.loads(json.dumps(d))
                bad["gate"]["E512_s1"] = 2e-6
                ok, lines = Z.twonn_lines(bad)
                self.assertFalse(ok)
                self.assertNotIn("RULE", "\n".join(lines))
                bad = {**d, "gate": {k: v for k, v in d["gate"].items() if k != "E512_s1"}}
                self.assertFalse(Z.twonn_lines(bad)[0])
                # another order of the same people in a new code; other near-twins in one seed
                for path, change, said in ((root / files["C8"]["2"]["file"], lambda x: {**x, "ids_val": x["ids_val"][::-1]}, "GATE FAILS"), (root / files["O512"]["2"]["file"], lambda x: {**x, "code_val": x["code_val"] + 9 * np.random.default_rng(0).standard_normal(x["code_val"].shape)}, "STOP")):
                    x = dict(np.load(path))
                    np.savez(path, **change(x))
                    with self.assertRaises(SystemExit) as e:
                        quiet(Z.read, out, root)
                    self.assertIn(said, str(e.exception))
                    self.assertIsNone(ID.search(str(e.exception)))
                    np.savez(path, **x)


def part(job):
    root, mine, kind, how, chunk = job
    W, folder = NOW["W"], Path(root) / ("mine" if mine else "parts")
    flags = [y for f in W.B.FLAGS if f != "--adni" for y in (f, "none")]
    argv = ["x", "bias", str(folder / f"{kind}_{how}_{chunk.replace('/', 'of')}.npz"), "--kind", kind, "--how", how, "--chunk", chunk, "--measures", f"{root}/measures.json", "--adni", f"{root}/adni", *flags]
    with mock.patch.object(sys, "argv", argv):
        quiet(Z.main if mine else W.main)


class PartC(unittest.TestCase):
    def close(self, x, y, k):
        """The same numbers to 1e-12: the two joins may add up in another order."""
        self.assertEqual(set(x), set(y), k)
        self.assertTrue(all(np.allclose(x[i], y[i], rtol=0, atol=1e-12) for i in x), (k, x, y))

    def test_same_as_stage_347(self):
        """Stage 150's names on five of the stand-in's contrastive codes: this stage's parts, join and words against stage 347's own on the same codes."""
        import test_widths347 as T

        twin = {"O1024": "C256", "O512": "C512", "O128": "C128", "O64": "C64", "O32": "C8"}
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            W = NOW["W"] = T.make(root)
            more = {o: {s: {**W.FILES[c][s], "step": W.FILES[c][s]["want_step"]} for s in Z.RUNS} for o, c in twin.items()}
            for x in ("parts", "mine"):
                (root / x).mkdir()
            with mock.patch.dict(Z.MORE, more):
                own = [(k, h, f"{i}/6") for k, h in Z.kinds(Z.stage347()) for i in range(6)]
                self.assertEqual(len(own), 168)
                with T.X.tables(), multiprocessing.get_context("fork").Pool(4) as pool:
                    pool.map(part, [(t, False, *x) for x in W.PARTS] + [(t, True, *x) for x in own], chunksize=2)
                for (k, h), (folder, stem) in W.SAVED.items():
                    (root / "adni" / folder / "parts").mkdir(parents=True, exist_ok=True)
                    for i in range(6):
                        (root / "adni" / folder / "parts" / f"{stem}_{i}of6.npz").write_bytes((root / "parts" / f"{k}_{h}_{i}of6.npz").read_bytes())
                ask = lambda parts, out: mock.Mock(out=root / out, parts=root / parts, measures=root / "measures.json", adni=root / "adni")
                quiet(W.join, ask("parts", "theirs.json"))
                quiet(Z.join, ask("mine", "mine.json"))
                a, b = (json.loads((root / f"{x}.json").read_text()) for x in ("theirs", "mine"))
                self.assertEqual((len(b["codes"]), len(b["against 512"])), (25, 40))
                for k, v in b["against 512"].items():
                    scans, w, way = k.split("; ")
                    self.close(v, a["against 512"][f"contrastive; {scans}; {twin['O' + w][1:]}; {way}"], k)
                for k, v in b["codes"].items():
                    scans, w = k.split("; ")
                    other = a["codes"][f"contrastive; {scans}; {twin['O' + w][1:]}"]
                    for way in ("as now", W.GENTLE):
                        self.close(v[way], {"bias": other[way]["bias"]}, k)
                    self.close({"read": v["read"]}, {"read": other["read"]}, k)
                for h, v in b["control"].items():
                    self.close(v, a["control"][h], h)
                self.close({"x": b["nothing adjusted"]}, {"x": a["nothing adjusted"]}, "nothing adjusted")
                with mock.patch.object(W.M, "CONTROL", .15):
                    ok, lines = Z.bias_lines(b)
                    self.assertTrue(ok, lines)
                    self.assertIn("COSTS" if W.word(b["against 512"][f"one scan; 1024; {W.GENTLE}"]) == "costs" else W.word(b["against 512"][f"one scan; 1024; {W.GENTLE}"]).upper(), "\n".join(lines))
                    for key, by in (("512 units, bias", .0021), ("512 units, unread", .0021), ("nothing adjusted", 2e-9)):
                        ok, lines = Z.bias_lines({**b, "gate": {**b["gate"], key: by}})
                        self.assertFalse(ok)
                        self.assertNotIn("PART C", "\n".join(lines))
                self.assertIsNone(ID.search((root / "mine.json").read_text()))


if __name__ == "__main__":
    unittest.main()
