"""Tests for quick check Q (both304.py). Stand-in data only: no ADNI data."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import both304 as B
import core281 as C
import score281 as S

N_TRAIN, N = 140, 200
RNG = np.random.default_rng(0)
Z = RNG.standard_normal((N, 3))


def rep(gains, units=10):
    x = np.stack([np.tanh(Z * g @ RNG.standard_normal((3, units))) + .6 * RNG.standard_normal((N, units)) for g in gains])
    return ("code", units, None, x[:, :N_TRAIN], x[:, N_TRAIN:])


# contrastive codes hold factor 0 in both scans; autoencoder codes hold it in FLAIR only
REPS = {**{x: rep((1.5, 1.5)) for x in S.LABS["R"]}, **{x: rep((np.array([0, 1.5, 1.5]), 1.0)) for x in S.LABS["A"]},
        S.IMAGE: rep((.7, .7), 6)}
ROWS = np.sort(np.r_[RNG.choice(N_TRAIN, 110, replace=False), N_TRAIN + RNG.choice(N - N_TRAIN, 45, replace=False)])
Y = (Z @ np.array([[1., .5], [0, 1], [0, 0]]) + .4 * RNG.standard_normal((N, 2)))[ROWS]


class Quick(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = C.read_group(REPS, ROWS, N_TRAIN, Y, C.predict_k("wide"), labels=B.LABELS, boot_seed=C.BOOT_SEED_FS)
        cls.parts = {}
        for h in B.HOW:
            r2, boot, held = B.read(REPS, ROWS, N_TRAIN, Y, None, C.BOOT_SEED_FS, h)
            cls.parts[h] = B.SimpleNamespace(names=["ST128SV", "ST96SV"], r2=r2, boot=boot, held=held, n=len(ROWS))
        cls.sum = B.summary(cls.parts, np.array([True, True]))

    def test_one_scan_reads_are_stage_281s(self):
        for h in C.VIEWS:
            for i, lab in enumerate(B.LABELS):
                np.testing.assert_allclose(self.parts[h].r2[i], self.full["r2h"][lab][h]["kernel"], atol=1e-9)
        feats = C.features(self.full, ["ST128SV", "ST96SV"], S.LABS["R"], S.LABS["A"])
        for j, f in enumerate(feats):
            for k in ("R", "A", "delta", "lo", "hi"):
                self.assertAlmostEqual(self.sum["one"][k][j], f[k], places=5)

    def test_joined_block(self):
        x = B.block(REPS["image"], "both")
        self.assertEqual(x.shape, (N, 12))
        np.testing.assert_array_equal(x[:, :6], C.bank_rows(REPS["image"], 0))
        np.testing.assert_array_equal(x[:, 6:], C.bank_rows(REPS["image"], 1))

    def test_joining_helps_the_code_that_splits_content(self):
        self.assertGreater(self.sum["gain_A"]["gain"][0], self.sum["gain_R"]["gain"][0])

    def test_reading_one_model_alone_gives_the_same_numbers(self):
        r2, boot, _ = B.read(REPS, ROWS, N_TRAIN, Y, None, C.BOOT_SEED_FS, "both", B.CODES["A"])
        np.testing.assert_allclose(r2, B.pick(self.parts["both"].r2, "A"), atol=1e-9)
        np.testing.assert_allclose(boot, B.pick(self.parts["both"].boot, "A"), atol=1e-6)

    def test_words(self):
        self.assertEqual(B.word(.05, .001, .1), "the lead holds")
        self.assertEqual(B.word(.049, .001, .1), "no clear difference")
        self.assertEqual(B.word(.2, -.001, .4), "no clear difference")
        self.assertEqual(B.word(-.05, -.1, -.001), "the lead reverses")
        self.assertEqual(B.word(-.2, -.4, .001), "no clear difference")

    def test_join_and_rule_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            feats = [dict(f, image_readable_old=True) for f in C.features(self.full, ["ST128SV", "ST96SV"], S.LABS["R"], S.LABS["A"])]
            (tmp / "ref.json").write_text(json.dumps({"freesurfer": {t: {"features": feats} for t in ("whole", "own")},
                                                      "clinical": {"features": [dict(feats[0], name=B.UCD)]}}))
            paths = []
            for t in B.TABLES:
                for h in B.HOW:
                    p, k = self.parts[h], 1 if t == "wmh" else 2
                    for c in B.CODES:
                        paths.append(tmp / f"{t}_{h}_{c}.npz")
                        np.savez(paths[-1], table=t, how=h, code=c, names=[B.UCD] if k == 1 else p.names, held=p.held, n=p.n,
                                 r2=B.pick(p.r2, c)[:, :k], boot=B.pick(p.boot, c)[..., :k])
            with self.assertRaises(AssertionError):
                B.join(tmp / "short.json", tmp / "ref.json", paths[:-1])
            B.join(tmp / "out.json", tmp / "ref.json", paths)
            self.assertTrue(B.rule(tmp / "out.json", tmp / "rule.txt"))
            d = json.loads((tmp / "out.json").read_text())
            d["own"]["largest_miss"] = .0021
            (tmp / "bad.json").write_text(json.dumps(d))
            self.assertFalse(B.rule(tmp / "bad.json", tmp / "bad.txt"))
            self.assertNotIn("RULE Q", (tmp / "bad.txt").read_text())


if __name__ == "__main__":
    unittest.main()
