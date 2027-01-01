"""Tests for stage 304's bias test (bias304.py). Stand-in data only: no ADNI data."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import adni_anchors as A
import bias304 as F
import both304 as B
import core281 as C
import score281 as S

N_TRAIN, N = 250, 430
RNG = np.random.default_rng(5)
Z = RNG.standard_normal((N, 3))


def rep(gains, units=12):
    x = np.stack([np.tanh(Z * g @ RNG.standard_normal((3, units))) + .6 * RNG.standard_normal((N, units)) for g in gains])
    return ("code", units, None, x[:, :N_TRAIN], x[:, N_TRAIN:])


REPS = {**{x: rep((1.5, 1.5)) for x in S.LABS["R"]}, **{x: rep((np.array([0, 1.5, 1.5]), 1.0)) for x in S.LABS["A"]}, S.IMAGE: rep((.7, .7), 6)}
ROWS = np.sort(np.r_[RNG.choice(N_TRAIN, 220, replace=False), N_TRAIN + RNG.choice(N - N_TRAIN, 170, replace=False)])
NAMES = ["ST9SV", F.VENT, "ST7SV", B.LESION]
Y = (Z @ np.array([[0, .5, .3, 1.], [1, 1, 0, 0], [0, 0, 1, .2]]) + .4 * RNG.standard_normal((N, 4)))[ROWS] * 3 + 7
COV = RNG.standard_normal((len(ROWS), 2))
IDS = (np.arange(N_TRAIN), np.arange(N_TRAIN, N))


class Pieces(unittest.TestCase):
    def test_reader_is_stage_281s(self):
        x, y = REPS["image"][3][0], Z[:N_TRAIN] + RNG.standard_normal((N_TRAIN, 3))
        want = C.predict_k("wide")(x[:200], x[200:], y[:200])["kernel"]
        np.testing.assert_array_equal(F.reader(x[:200], x[200:], y[:200])["kernel"], want)

    def test_reading_with_the_studies_beside_it_changes_nothing(self):
        """Each column is read by itself: the measure's read is quick check Q's although 200 study columns are read with it."""
        x, held = {"c": B.block(REPS[S.LABS["R"][0]], "both")[ROWS]}, ROWS >= N_TRAIN
        e = F.estimate(x, Y, NAMES, held, C.BOOT_SEED_FS, 5)
        r2, boot, _ = B.read(REPS, ROWS, N_TRAIN, Y, None, C.BOOT_SEED_FS, "both", S.LABS["R"][:1])
        np.testing.assert_allclose(1 - e["unread"]["c"][0], r2[0], atol=1e-9)
        np.testing.assert_allclose(1 - e["unread"]["c"][1:], boot[0], atol=1e-6)

    def test_bias_and_price_by_hand(self):
        n = 60
        a, y = RNG.standard_normal((n, 2)) + 1, RNG.standard_normal((n, 2))
        w, idx = F.weights(n, 3), A.boot_indices(n, seed=3)
        self.assertEqual(w.shape, (A.BOOT + 1, n))
        for row, people in ((0, np.arange(n)), (1, idx[0]), (77, idx[76])):
            for j in range(2):
                p, q = a[people, j], y[people, j]
                self.assertAlmostEqual(F.left(w, a, y)[row, j], np.linalg.lstsq(p[:, None], q, rcond=None)[0][0] - 1, places=10)
                self.assertAlmostEqual(F.price(w, a, y)[row, j], np.polyfit(p, q, 1)[0] - 1, places=10)

    def test_studies(self):
        m = np.random.default_rng(1).standard_normal(4000)
        a, y = F.studies(m, "ST128SV", 50)
        a2, y2 = F.studies(m, "ST128SV", 50)
        np.testing.assert_array_equal(a, a2), np.testing.assert_array_equal(y, y2)
        self.assertGreater(np.mean(a != F.studies(m, "ST96SV", 50)[0]), .3)
        self.assertGreater(np.mean(a[:, 0] != a[:, 1]), .3)
        self.assertEqual(set(np.unique(a)), {0., 1.})
        for lo, hi in ((-9, -1), (-.2, .2), (1, 9)):
            k = (m > lo) & (m < hi)
            self.assertAlmostEqual(a[k].mean(), (.1 + .8 / (1 + np.exp(-m[k]))).mean(), delta=.01)
        e = y - m[:, None] - a
        self.assertAlmostEqual(e.mean(), 0, delta=.01), self.assertAlmostEqual(e.std(), 1, delta=.01)

    def test_known_answers(self):
        """A code that holds the measure leaves almost no bias, noise leaves the whole price, half a code leaves about price x unread share."""
        r = np.random.default_rng(8)
        n, held = 900, np.arange(900) >= 500
        m = r.standard_normal((n, 1))
        code = lambda q: np.hstack([np.sqrt(q) * m + np.sqrt(1 - q) * r.standard_normal((n, 1)), r.standard_normal((n, 9))])
        e = F.estimate({"all": code(1.), "none": code(0.), "half": code(.5)}, m, ["x"], held, 1, 60)
        t = F.estimate(None, m, ["x"], held, 1, 60)
        p = e["price"][0, 0]
        np.testing.assert_allclose(t["price"], e["price"])
        self.assertGreater(p, .5)
        self.assertLess(abs(t["bias"]["true"][0, 0]), .03), self.assertLess(abs(e["bias"]["all"][0, 0]), .04)
        self.assertAlmostEqual(e["bias"]["none"][0, 0], p, delta=.05)
        self.assertAlmostEqual(e["bias"]["half"][0, 0], p * e["unread"]["half"][0, 0], delta=.05)

    def test_words(self):
        self.assertEqual([F.word_r1(*x) for x in ((.101, .3), (.10, .3), (.02, .099), (.02, .10))],
                         ["clear bias is left", "unclear", "little bias is left", "unclear"])
        self.assertEqual([F.word_r2(*x) for x in ((.01, .05), (.04, .051), (.051, .2), (.05, .2))],
                         ["the rule gives the size", "unclear", "it does not", "unclear"])
        up = [.01] * 9
        self.assertEqual(F.word_r3(.06, .001, .1, up), "the autoencoder costs more")
        self.assertEqual(F.word_r3(.059, .001, .1, up), "no clear difference")
        self.assertEqual(F.word_r3(.1, -.001, .2, up), "no clear difference")
        self.assertEqual(F.word_r3(.1, .05, .2, up[:8] + [-.001]), "no clear difference")
        self.assertEqual(F.word_r3(-.06, -.1, -.001, [-.01] * 9), "the contrastive code costs more")

    def test_average_miss_is_taken_within_each_code(self):
        """Two seeds that miss by +.1 and -.1 miss by .1, not by 0."""
        b, p, u = np.zeros((2, 3, 4)), np.ones((3, 4)), np.full((2, 3, 4), .5)
        b[0], b[1] = .6, .4
        np.testing.assert_allclose(F.average_miss(b, p, u), .1)

    def test_seed_pairs(self):
        a, r = np.arange(12.).reshape(3, 4), np.array([[1.], [5.], [2.]]) * np.ones((3, 4))
        d, pairs = F.compare(a, r)
        self.assertEqual(d[0], 4 - 2)
        self.assertEqual(sorted(pairs), sorted(x - y for x in (0, 4, 8) for y in (1, 5, 2)))


class EndToEnd(unittest.TestCase):
    def test_commands(self):
        def fake_load(a):
            return REPS, IDS, B.CODES[a.code] if a.code in B.CODES else None if a.code == "true" else B.CODES[a.code[0]]

        def fake_table(t, _ids, _a):
            return ([B.UCD], ROWS, Y[:, 3:], COV, C.BOOT_SEED) if t == "wmh" else (list(NAMES), ROWS, Y, None, C.BOOT_SEED_FS)

        best = [B.LESION, "ST9SV", F.VENT]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(F, "load", side_effect=fake_load), mock.patch.object(B, "table", side_effect=fake_table):
            tmp = Path(tmp)
            (tmp / "p").mkdir()
            (tmp / "m.json").write_text(json.dumps({"measures": [{"name": x} for x in best]}))
            for s, h, c in F.JOBS:
                n = 2 if s == "best" else 1
                for i in range(n):
                    F.part_cmd(SimpleNamespace(out=tmp / "p" / f"{s}_{h}_{c}_{i}of{n}.npz", set=s, how=h, code=c, measures=tmp / "m.json", chunk=f"{i}/{n}", image=None))
            read = lambda t, h, c: B.read(REPS, ROWS, N_TRAIN, *(fake_table(t, 0, 0)[i] for i in (2, 3, 4)), h, B.CODES[c])[0]
            both = {t: {c: read(t, "both", c) for c in B.CODES} for t in ("whole", "wmh")}
            refq = {t: {"names": fake_table(t, 0, 0)[0], "both": {"R_seeds": v["R"].tolist(), "A_seeds": v["A"].tolist(), "image": v["image"][0].tolist(),
                                                                  "R": np.median(v["R"], 0).tolist(), "A": np.median(v["A"], 0).tolist()}} for t, v in both.items()}
            one = {c: np.median((read("whole", "T1", c) + read("whole", "FLAIR", c)) / 2, 0) for c in ("R", "A")}
            feats = [{"name": x, "R": float(one["R"][j]), "A": float(one["A"][j])} for j, x in enumerate(NAMES)]
            files = {"281": {"freesurfer": {"whole": {"features": feats}, "own": {"features": []}}, "clinical": {"features": []}}, "q": refq,
                     "w": {w: {"whole": refq["whole"]} for w in ("256", "128")}}
            for k, v in files.items():
                (tmp / f"{k}.json").write_text(json.dumps(v))
            a = SimpleNamespace(out=tmp / "o.json", parts=tmp / "p", measures=tmp / "m.json", ref281=tmp / "281.json", refq=tmp / "q.json", refw=tmp / "w.json")
            F.join(a)
            self.assertTrue(F.rule(tmp / "o.json", tmp / "r.txt"))
            text, d = (tmp / "r.txt").read_text(), json.loads((tmp / "o.json").read_text())
            self.assertLess(max(d["gate"]["reads"].values()), 1e-6)
            for word in ("RULE R1", "RULE R2", "RULE R3", "GATES PASS"):
                self.assertIn(word, text)
            # split and unsplit parts give the same numbers, in the list's order
            F.part_cmd(SimpleNamespace(out=tmp / "all.npz", set="best", how="both", code="A", measures=tmp / "m.json", chunk="0/1", image=None))
            whole, got = np.load(tmp / "all.npz"), F.gather(tmp / "p", best)["best", "both", "A"]
            self.assertEqual([str(x) for x in whole["names"]], best)
            for k in ("bias", "unread", "price"):
                np.testing.assert_allclose(got[k], whole[k], atol=1e-9)
            self.assertAlmostEqual(d["codes"]["best both A"][B.LESION]["bias"][0], float(np.median(whole["bias"][:, 0, 0])), places=9)
            # the autoencoder's stand-in holds the lesion factor in one scan only, so it leaves more bias
            self.assertGreater(d["between"][f"one {B.LESION}"]["delta"][0], .03)
            # any gate that fails stops the reading
            for k, change in (("q", lambda v: v["whole"]["both"]["R_seeds"][1].__setitem__(0, v["whole"]["both"]["R_seeds"][1][0] + .0021)),
                              ("281", lambda v: v["freesurfer"]["whole"]["features"][3].__setitem__("A", 0.)),
                              ("w", lambda v: v["128"]["whole"]["both"]["R"].__setitem__(1, 0.))):
                bad = json.loads(json.dumps(files[k]))
                change(bad)
                (tmp / f"{k}.json").write_text(json.dumps(bad))
                F.join(a)
                self.assertFalse(F.rule(tmp / "o.json", tmp / "bad.txt"))
                self.assertNotIn("RULE", (tmp / "bad.txt").read_text())
                (tmp / f"{k}.json").write_text(json.dumps(files[k]))
            next((tmp / "p").glob("two_T1_R_*")).unlink()
            with self.assertRaises(AssertionError):
                F.join(a)

    def test_gate_three(self):
        g = {"reads": {"x": .001}, "true": [.01, -.02], "nothing": [.6, .5]}
        self.assertTrue(F.passed(g))
        for k, v in (("true", [.031, 0]), ("true", [0, -.031]), ("nothing", [.29, .6]), ("reads", {"x": .0021})):
            self.assertFalse(F.passed({**g, k: v}))


if __name__ == "__main__":
    unittest.main()
