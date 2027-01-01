"""Tests for stage 312 (breakdown312.py). Stand-in data only: no ADNI data."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import both304 as B
import breakdown312 as D
import core281 as C
import score260
import score281 as S
import test_both304 as Q
import widths304 as W

NAMES = ["ST128SV", "ST96SV"]


class Breakdown(unittest.TestCase):
    def test_paths(self):
        for w in D.WIDTHS:
            p = {k: str(v) for k, v in D.code_paths("/adni", w).items()}
            self.assertEqual(list(p), D.LABS)
            self.assertEqual(len(set(p.values())), 6)
        self.assertEqual(p["Rstop_s1"], "/adni/stage288/exports_ckpt/adni_n4_96_codebatch_predict0_c64_20k_j3_aeenc_scanonly_s1_step12k.npz")
        self.assertEqual(p["ae512_s2"], "/adni/stage175/ae96_u64_s2/trained.npz")

    def test_words(self):
        self.assertEqual([D.falls(x) for x in ([-.06, -.1, -.01], [-.06, -.1, .01], [-.04, -.05, -.03])], ["keeps falling", "no clear fall", "no clear fall"])
        self.assertEqual(D.clear({"delta": [.06, .06, -.05, .04], "lo": [.01, -.01, -.1, .03], "hi": [.1, .1, -.01, .05]}), (1, 1))

    def test_leading_patterns_and_directions(self):
        rep = Q.REPS["Rstop_s1"]
        whole, three = D.leading(rep, 10), D.leading(rep, 3)
        x = (rep[3][0] - rep[3][0].mean(0)) / rep[3][0].std(0)
        np.testing.assert_allclose(whole[3][0], x, atol=1e-9)  # every pattern kept: the standardized code itself
        self.assertEqual((np.linalg.matrix_rank(three[3][0], tol=1e-6), three[4].shape), (3, rep[4].shape))
        r = np.random.default_rng(0)
        for k in (1, 5):  # a code with k equal directions uses k of them
            z = r.standard_normal((4000, k)) @ np.linalg.qr(r.standard_normal((20, 20)))[0][:k]
            self.assertAlmostEqual(D.directions((0, 0, 0, None, np.stack([z / z.std(0), z])))[1], k, delta=.5)

    def test_plan(self):
        tabs = {"whole": (NAMES, range(9)), "own": (NAMES, range(9)), "a": (["a", B.UCD], range(7)), "b": (["b"], range(8)), "c": (["c", "age"], range(5))}
        first, rest = D.plan(tabs)
        self.assertEqual(len(first), 4 + 24 + 36 + 4 * 18)
        self.assertEqual(len(rest), (3 * 18 + 6) + 4 * 18)
        self.assertEqual(len(set(first + rest)), len(first + rest))
        self.assertEqual(rest[0][0], 64)

    def test_end_to_end(self):
        """read (with workers), join and rule on stand-in codes; the numbers are both304's own summary."""
        codes = {w: {k: r for k, r in Q.REPS.items() if k != S.IMAGE} for w in D.WIDTHS}
        ids = (np.arange(Q.N_TRAIN), np.arange(Q.N_TRAIN, Q.N))
        cov = np.random.default_rng(1).standard_normal((len(Q.ROWS), 3))
        tabs = {"whole": (NAMES, Q.ROWS, Q.Y, None, C.BOOT_SEED_FS), "own": (NAMES, Q.ROWS, Q.Y[:, ::-1], None, C.BOOT_SEED_FS),
                B.UCD: ([B.UCD], Q.ROWS, Q.Y[:, :1], cov, C.BOOT_SEED), "mmse": (["mmse"], Q.ROWS, Q.Y[:, 1:], cov, C.BOOT_SEED)}

        def reads(t, h, c):
            names, rows, y, cv, seed = tabs[t]
            score260.RECORD.clear()
            return B.read(Q.REPS, rows, Q.N_TRAIN, y, cv, seed, h, B.CODES[c])

        want = {t: B.summary({h: SimpleNamespace(**dict(zip(("r2", "boot"), (np.concatenate([reads(t, h, c)[i] for c in B.CODES]) for i in (0, 1))))) for h in B.HOW},
                             np.array([True, True]) if t in D.FS else None) for t in tabs}
        with tempfile.TemporaryDirectory() as tmp:
            adni, out = Path(tmp) / "adni", Path(tmp) / "out"
            for f in ("stage281", "stage288", "stage304/widths/parts"):
                (adni / f).mkdir(parents=True)
            keys = ("R", "A", "delta", "lo", "hi")
            feats = [{"name": B.UCD, **{k: want[B.UCD]["one"][k][0] for k in keys}}, {"name": "mmse", **{k: 9 for k in keys}}]
            (adni / "stage281/score.json").write_text(json.dumps({"freesurfer": {t: {"features": [{"name": x, "image_readable_old": True} for x in tabs[t][0]]} for t in D.FS},
                                                                  "clinical": {"features": feats}}))
            m = {}
            for t in D.FS:
                score260.RECORD.clear()
                res = C.read_group(Q.REPS, Q.ROWS, Q.N_TRAIN, tabs[t][2], C.predict_k("old"), labels=D.LABS, boot_seed=C.BOOT_SEED_FS)
                m[t] = {"M": {f"{W.FAMILY[c]}64": {"heldout": {"point": S.m_of(res, B.CODES[c], np.array([True, True]))}} for c in "RA"}}
            (adni / "stage288/score.json").write_text(json.dumps({"anatomy": m}))
            (adni / "stage304/widths/result.json").write_text(json.dumps({str(w): {"wmh": want[B.UCD]} for w in (512, 256, 128)}))
            (adni / "stage304/quick/parts").mkdir(parents=True)
            for c in "RA":
                for h in B.HOW:
                    r2, boot, held = reads("whole", h, c)
                    for w, more in ((512, 0), (256, .2), (128, .1)):
                        f = f"quick/parts/whole_{h}_{c}.npz" if w == 512 else f"widths/parts/w{w}_whole_{h}_{c}.npz"
                        np.savez(adni / "stage304" / f, names=NAMES, r2=r2 + more, boot=boot + more)
            (Path(tmp) / "types.json").write_text(json.dumps({"lesions": NAMES[:1], "ventricles": NAMES[1:]}))
            a = SimpleNamespace(out=str(out), procs=3, adni=str(adni))
            with mock.patch.object(D, "load", return_value=(codes, ids)), mock.patch.object(D, "tables", return_value=(tabs, {B.UCD: "white matter", "mmse": "cognition"})), \
                    mock.patch.object(D, "LEADING", (2, 10)), mock.patch.object(D, "TYPES", Path(tmp) / "types.json"):
                D.read_cmd(a)
                D.read_cmd(a)  # a restarted pod reads its saved parts
            first, d = (json.loads((out / f).read_text()) for f in ("first.json", "result.json"))
            self.assertLess(max(d["gate"].values()), 1e-6)
            self.assertEqual((list(first["labels"]), list(d["labels"]), d["one_scan_gate_labels"]), ([B.UCD], [B.UCD, "mmse"], 1))
            self.assertNotIn("one", d["labels"]["mmse"]["512"])
            for got, t in ((d["64"]["whole"], "whole"), (d["64"]["own"], "own"), (d["labels"]["mmse"]["64"], "mmse"), (d["labels"][B.UCD]["256"], B.UCD)):
                for h in ("both", "one", "T1"):
                    for k in keys:
                        np.testing.assert_allclose(got[h][k], want[t][h][k], atol=1e-6)
            for k in ("R", "A", "delta", "lo", "hi"):
                self.assertAlmostEqual(d["64"]["whole"]["both"]["mean"][k], want["whole"]["both"]["mean"][k], places=6)
            np.testing.assert_allclose(d["change"][B.LESION]["R"], [-.1] * 3, atol=1e-6)
            np.testing.assert_allclose(d["change"][B.UCD]["A"], [0] * 3, atol=1e-9)
            x = d["types"]["ventricles"]
            for h in ("both", "one"):
                np.testing.assert_allclose([x[h][w]["change"]["R"] for w in ("512", "256", "128", "64")], [[0] * 3, [.2] * 3, [.1] * 3, [0] * 3], atol=1e-6)
                self.assertAlmostEqual(x[h]["64"]["A"], want["whole"][h]["A"][1], places=6)
                np.testing.assert_allclose(x[h]["64"]["lead"], [want["whole"][h][k][1] for k in ("delta", "lo", "hi")], atol=1e-6)
            np.testing.assert_allclose(d["leading"]["lesions"]["10"]["change"]["A"], [0] * 3, atol=1e-6)  # all 10 units kept
            self.assertLess(d["leading"]["lesions"]["2"]["change"]["R"][0], 0)
            with mock.patch.object(D, "LEADING", (2, 10)):
                self.assertTrue(D.rule(out / "result.json", out / "rule.txt"))
            self.assertIn("contrastive -0.100 [-0.100, -0.100]: keeps falling", (out / "rule.txt").read_text())
            d["gate"]["x"] = .01
            (out / "bad.json").write_text(json.dumps(d))
            self.assertFalse(D.rule(out / "bad.json"))

    def test_types_cover_every_measure_once(self):
        x = json.loads(D.TYPES.read_text())
        self.assertEqual((sum(map(len, x.values())), len({n for v in x.values() for n in v}), x["White-matter lesions"]), (253, 253, [B.LESION]))


if __name__ == "__main__":
    unittest.main()
