"""Tests of score359.py on stage 357's made-up people (test_score357.world). No real data.   bash run_tests.sh"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import score359 as V
import test_score357 as T

Z = V.Z


def fine(root):
    """1 mm codes of the same people, their held-out people in another order and split; 512 units hold 30 dimensions, the others 12."""
    n = sum(T.N.values())
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(n)])
    order = np.r_[np.random.default_rng(1).permutation(200), 200 + np.random.default_rng(2).permutation(160)]
    files = {}
    for j, kind in enumerate(V.KINDS):
        w = next(w for w in V.WIDTHS if kind in (V.CON[w], *V.AUTO[w]))
        for s in V.RUNS:
            r = np.random.default_rng([99, j, int(s)])
            x = T.flat(n, 30 if w == 512 else 12, w, .2, r)
            for a, b in ((201, 221), (231, 281)):  # two of the three pairs are close at 1 mm too
                x[:, b] = x[:, a] + 1e-3 * r.standard_normal((2, w))
            p = root / "codes" / f"{kind}_s{s}.npz"
            cut = dict(zip(T.N, (order[:200], order[200:290], order[290:])))
            np.savez(p, **{f"code_{k}": x[:, i] for k, i in cut.items()}, **{f"ids_{k}": ids[i] for k, i in cut.items()})
            files.setdefault(kind, {})[s] = {"file": f"codes/{p.name}", "units": w}
    return files


class Words(unittest.TestCase):
    def test_rule_d(self):
        two = {w: [20.] * 3 for w in V.WIDTHS}
        at = lambda *x: {w: [v] * 3 for w, v in zip(V.WIDTHS, x)}
        for want, x in (("more at 1 mm", (22, 22, 22, 22)), ("same", (21.75, 22, 22, 22)), ("unclear", (20, 24, 24, 24)), ("unclear", (19, 25, 24, 24)), ("fewer at 1 mm", (18, 18, 18, 18)), ("same", (18.25, 18, 18, 18)),
                        ("unclear", (20, 16, 16, 16)), ("same", (19, 21, 20, 20)), ("more at 1 mm", (20.25, 24, 24, 24))):
            self.assertEqual(V.rule_d(at(*x), two)[1], want, x)
        self.assertEqual(V.rule_d({w: [19, 19, 40] for w in V.WIDTHS}, two)[1], "unclear")  # the means are higher, the medians are not

    def test_rule_g(self):
        for want, a in (("keeps growing", 23), ("does not grow after 64 units", 22.75), ("does not grow after 64 units", 17.25), ("falls", 17)):
            self.assertEqual(V.rule_g({64: [20] * 3, 128: [20] * 3, 256: [a] * 3, 512: [a] * 3})[1], want, a)

    def test_known_2mm(self):
        """Stage 357's saved readings give the G of -.2 that the rules quote."""
        d = json.loads((Path(V.__file__).parents[1] / "stage357/out/twonn.json").read_text())["codes"]
        self.assertAlmostEqual(V.rule_g({w: [d[f"C{w}"][s]["t_m"] for s in V.RUNS] for w in V.WIDTHS})[0], -.2, delta=.05)

    def test_lists(self):
        self.assertEqual((len(V.KINDS), len(set(V.KINDS))), (12, 12))
        for w in V.WIDTHS:
            for k in (V.CON[w], *V.AUTO[w]):
                self.assertEqual({V.FINE[k][s]["units"] for s in V.RUNS}, {w})
                self.assertTrue(all(("aeenc5" if k[0] == "R" else "aerecon5") in V.FINE[k][s]["file"] and "n4_192" in V.FINE[k][s]["file"] for s in V.RUNS))
            for s in V.RUNS:  # the autoencoder trained as long has the contrastive code's step
                self.assertEqual(V.FINE[V.AUTO[w][1]][s]["step"], V.FINE[V.CON[w]][s]["step"])


class Whole(unittest.TestCase):
    def test_whole(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            files, small, out = T.world(root), fine(root), root / "out.json"
            (root / "stage357").mkdir()
            with mock.patch.multiple(Z, files_347=lambda: {k: v for k, v in files.items() if k[0] in "CA"}, MORE={k: v for k, v in files.items() if k[0] not in "CA"}, HELD=144, SUBSETS=2, SUBSET=113), \
                    mock.patch.object(V, "FINE", small):
                T.quiet(Z.read, root / "stage357" / "twonn.json", root)
                _, printed = T.quiet(V.read, out, root)
                d = json.loads(out.read_text())
                ok, lines = V.lines_of(d)
                text = "\n".join(lines)
                self.assertTrue(ok, text)
                self.assertEqual((d["people"], len(d["gate"]), len(d["codes"])), (141, 12, 16))
                self.assertLess(max(d["gate"].values()), 1e-9)
                self.assertTrue(all(v["of the three pairs"] == 2 for v in d["near-twins"].values()), d["near-twins"])
                self.assertIsNone(T.ID.search(out.read_text() + printed + text))
                self.assertTrue(all(("t_m" in r) == (k[0] != "P") for k, v in d["codes"].items() for r in v.values()))
                # the people are the right ones: the same reading by hand from the file's own order
                with np.load(root / small["R64"]["1"]["file"]) as f:
                    num = lambda k: np.array([int(i[:3]) for i in f[f"ids_{k}"]])
                    a, tr = f["code_train"], num("train")
                    b, he = np.concatenate([f["code_val"], f["code_test"]], 1), np.r_[num("val"), num("test")]
                    a = a[:, tr % 10 != 9]
                b = ((b - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)).mean(0)[(he % 10 != 9) & ~np.isin(he, (221, 281, 331))]
                self.assertEqual(len(b), 141)
                self.assertAlmostEqual(Z.twonn(b), d["codes"]["R64"]["1"]["t_m"], places=9)
                # the gate, on each of the three readings
                for k in V.KEYS:
                    s = json.loads((root / "stage357" / "twonn.json").read_text())
                    s["codes"]["C256"]["2"][k] += 2e-6
                    keep = (root / "stage357" / "twonn.json").read_bytes()
                    (root / "stage357" / "twonn.json").write_text(json.dumps(s))
                    T.quiet(V.read, out, root)
                    ok, lines = V.lines_of(json.loads(out.read_text()))
                    self.assertFalse(ok)
                    self.assertNotIn("RULE", "\n".join(lines))
                    (root / "stage357" / "twonn.json").write_bytes(keep)
                # one of the people is a training person at 1 mm, or missing
                p = root / small["P128"]["2"]["file"]
                x = dict(np.load(p))
                j = next(j for j, i in enumerate(x["ids_val"]) if int(i[:3]) % 10 != 9 and int(i[:3]) not in (221, 281, 331))
                x["ids_val"] = x["ids_val"].copy()
                x["ids_val"][j] = "999_S_9999"
                np.savez(p, **x)
                with self.assertRaises(SystemExit) as e:
                    T.quiet(V.read, out, root)
                self.assertIn("STOP: 1 of the 141", str(e.exception))
                self.assertIsNone(T.ID.search(str(e.exception)))


if __name__ == "__main__":
    unittest.main()
