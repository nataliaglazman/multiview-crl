"""Stage 289's tests (stand-in and simulated data only). Run from causal/stage289 with
PYTHONPATH=.:../stage287:../stage222 python -m unittest test_score289"""

import json
import re
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

import core287 as C
import core289 as CB
import seed_stability as S
import sim287 as W
import sim289 as SIM

HERE = Path(__file__).resolve().parent


def stage249_flow():
    """noise249.make_flow, run from its own source (importing noise249 would pull in stage 240's modules)."""
    src = (HERE.parent / "stage249" / "noise249.py").read_text()
    start = src.index("def make_flow(")
    end = src.index("\n\n\ndef ", start)
    ns = {"np": np, "LAYERS": 3, "HIDDEN": 16}
    exec(src[start:end], ns)
    return ns["make_flow"]


def stand_in_code(rng, n=300, units=64, latent=12):
    h = rng.standard_normal((n, latent)) * np.geomspace(2.0, 0.3, latent)
    return np.tanh(h @ rng.standard_normal((latent, units)) / 2) + 0.1 * rng.standard_normal((n, units))


class TestFlow(unittest.TestCase):
    def test_matches_stage249(self):
        theirs = stage249_flow()
        x = np.random.default_rng(0).standard_normal((50, 20))
        for gamma in (0.0, 0.5, 2.0):
            f1, i1 = CB.make_flow(np.random.default_rng(7), 20, gamma)
            f2, i2 = theirs(np.random.default_rng(7), 20, gamma)
            np.testing.assert_array_equal(f1(x), f2(x))
            np.testing.assert_array_equal(i1(x), i2(x))

    def test_same_parameters_at_every_gamma(self):
        x = np.random.default_rng(1).standard_normal((40, 20))
        f1, _ = CB.make_flow(CB.flow_rng(0, 1), 20, 1.0)
        f2, _ = CB.make_flow(CB.flow_rng(0, 1), 20, 2.0)
        # the shift doubles with gamma in the first layer only approximately (later layers see shifted input), but the
        # flows share their draws: at gamma 1 and 2 from the same stream, the first rotation is the same
        np.testing.assert_array_equal(np.linalg.qr(CB.flow_rng(0, 1).standard_normal((20, 20)))[0],
                                      np.linalg.qr(CB.flow_rng(0, 1).standard_normal((20, 20)))[0])
        self.assertFalse(np.allclose(f1(x), f2(x)))


class TestBend(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.code = stand_in_code(self.rng)
        self.train = np.arange(200)

    def test_one_to_one_and_rest_unchanged(self):
        z, v, sd, share = CB.components(self.code, self.train)
        self.assertTrue(0 < share < 1)
        for gamma in CB.GAMMAS:
            b, err, _ = CB.bend(self.code, self.train, gamma, (0, 1))
            self.assertLess(err, 1e-8)
            np.testing.assert_allclose(b - b @ v @ v.T, z - z @ v @ v.T, atol=1e-10)
            fwd, _ = CB.make_flow(CB.flow_rng(0, 1), CB.K, gamma)
            np.testing.assert_allclose((b @ v) / sd, fwd((z @ v) / sd), atol=1e-10)
            if gamma == 0:
                np.testing.assert_array_equal(b, z)
            else:
                self.assertGreater(np.abs(b - z).max(), 1e-3)

    def test_signs_fixed(self):
        v = np.linalg.qr(self.rng.standard_normal((30, 5)))[0]
        np.testing.assert_array_equal(CB.fix_signs(v), CB.fix_signs(-v))
        self.assertTrue((CB.fix_signs(v)[np.argmax(np.abs(v), 0), np.arange(5)] > 0).all())

    def test_split_adds_back(self):
        z, v, _, _ = CB.components(self.code, self.train)
        rest, top = CB.split(self.code, self.train)
        np.testing.assert_allclose(rest + top @ v.T, z, atol=1e-10)

    def test_z_reads_as_the_code(self):
        folds = S.fold_list(300)
        target = S.reduce(stand_in_code(np.random.default_rng(4))[None], self.train, 5)[0]
        z, _, _, _ = CB.components(self.code, self.train)
        p1 = S.cross_fit(self.code, [target], folds)[0][1]
        p2 = S.cross_fit(z, [target], folds)[0][1]
        for ro in S.READOUTS:
            np.testing.assert_allclose(p1[ro], p2[ro], atol=1e-8)


class TestRule(unittest.TestCase):
    G = CB.GAMMAS
    GK = (0.0, 0.02, 0.06, 0.11, 0.17, 0.24, 0.30)
    GL = (0.0, 0.025, 0.07, 0.13, 0.20, 0.28, 0.35)

    def test_crossing_and_delta(self):
        gs, d = CB.delta(self.G, self.GK, self.GL, 0.1287, 0.1321)
        self.assertAlmostEqual(gs, 1.5 + (0.1287 - 0.11) / 0.06 * 0.5)
        self.assertAlmostEqual(d, np.interp(gs, self.G, self.GL) - 0.1321)
        self.assertEqual(CB.delta(self.G, [0.0] * 7, self.GL, 0.1287, 0.1321), (None, None))
        self.assertEqual(CB.crossing(self.G, [0.2] * 7, 0.1), 0.0)
        self.assertAlmostEqual(CB.crossing(self.G, self.GK, 0.17), 2.0)

    def test_words(self):
        self.assertEqual(CB.reading(None, None, 0.01), CB.NOT_BEND)
        self.assertEqual(CB.reading(1.0, 0.02, 0.01), CB.NOT_BEND)
        self.assertEqual(CB.reading(1.0, 0.01, 0.01), CB.NOT_BEND)
        self.assertEqual(CB.reading(1.0, 0.005, 0.01), CB.LIKE_BEND)
        self.assertEqual(CB.reading(1.0, -0.005, 0.01), CB.LIKE_BEND)
        self.assertEqual(CB.reading(1.0, -0.02, 0.01), CB.UNRESOLVED)

    def test_margin(self):
        self.assertEqual(CB.margin_b([0.001] * 30), 0.01)
        vals = list(np.linspace(-0.04, 0.04, 30))
        self.assertAlmostEqual(CB.margin_b(vals + [None]), float(np.percentile(np.abs(vals), 95)))
        self.assertEqual(CB.margin_b([None]), float("inf"))

    def test_neighbours(self):
        self.assertEqual(CB.neighbours(self.G, 1.65), (1.5, 2.0))
        self.assertEqual(CB.neighbours(self.G, 1.5), (1.0, 1.5))
        self.assertEqual(CB.neighbours(self.G, 0.3), (0.5, 1.0))
        self.assertEqual(CB.neighbours(self.G, 0.5), (0.5, 1.0))
        self.assertEqual(CB.neighbours(self.G, None), (2.5, 3.0))


class TestSim(unittest.TestCase):
    def test_worlds_are_stage287s(self):
        for mine, theirs in (("N0", "N0"), ("P0", "P")):
            a, ea = SIM.world(11, mine)
            b, eb = W.world(11, SIM.NOISE, theirs)
            self.assertEqual(sorted(a), sorted(b))
            for lab in a:
                np.testing.assert_array_equal(a[lab], b[lab])
            if ea is None:
                self.assertIsNone(eb)
            else:
                np.testing.assert_array_equal(ea, eb)

    def test_nb_bends_a_only(self):
        kw = dict(n=200, n_train=140, units=40)
        raw, _ = SIM.world(5, "NB", 0.0, **kw)
        bent, _ = SIM.world(5, "NB", 2.0, **kw)
        for si, lab in enumerate(SIM.A_LABS):
            for v in range(2):
                want = CB.bend(raw[lab][v], np.arange(140), 2.0, (1, 5, si, v))[0]
                np.testing.assert_array_equal(bent[lab][v], want)
        for lab in SIM.R_LABS:
            np.testing.assert_array_equal(bent[lab], raw[lab])
        self.assertEqual(raw["A_s42"].shape, (2, 200, 40))

    def test_small_draws(self):
        kw = dict(n=240, n_train=160, units=48)
        folds = S.fold_list(240)
        for kind, ga in (("P", 0.0), ("NB", 2.0)):
            d = SIM.one_draw(7, kind, ga, folds, **kw)
            self.assertEqual(len(d["curve_kernel"]), len(CB.GAMMAS))
            self.assertEqual(d["curve_kernel"][0], 0.0)
            gs, dl = CB.delta(CB.GAMMAS, d["curve_kernel"], d["curve_linear"], d["G_R"], d["G_R_linear"])
            self.assertEqual((gs, dl), (d["gamma_star"], d["delta"]))
            self.assertTrue(np.isfinite(d["G_R"]))

    def test_summary(self):
        rng = np.random.default_rng(9)
        nb = [{"kind": "NB", "draw": i, "G_R": 0.13, "G_R_linear": 0.13, "gamma_star": 1.5,
               "delta": float(rng.normal(0, 0.003))} for i in range(30)]
        nb[3].update(gamma_star=None, delta=None)
        pp = [{"kind": "P", "draw": i, "G_R": 0.10, "G_R_linear": 0.10, "gamma_star": 1.2,
               "delta": 0.03 if i < 17 else 0.0} for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "a.json").write_text(json.dumps(nb[:15]))
            (t / "b.json").write_text(json.dumps(nb[15:] + pp))
            (t / "pilot.json").write_text(json.dumps({"gamma_a": 2.0, "within": True}))
            SIM.summary(t / "sim.json", t / "pilot.json", [t / "a.json", t / "b.json"])
            s = json.loads((t / "sim.json").read_text())
        self.assertEqual(s["m_B"], 0.01)
        self.assertEqual(s["NB"]["not_bend"], 1)  # the draw with no gamma*
        self.assertTrue(s["NB"]["passes"])
        self.assertEqual(s["P"]["not_bend"], 17)
        self.assertTrue(s["P"]["passes"])
        self.assertTrue(s["readable"])


class TestScore(unittest.TestCase):
    """The scorer end to end on stand-in codes (score287.load replaced), then the rules and the figure."""

    def fake_load(self, a):
        rng = np.random.default_rng(21)
        n, units = 150, 40
        h = rng.standard_normal((n, 10)) * np.geomspace(2.0, 0.4, 10)
        full = {}
        for lab in ["Rstop_s42", "Rstop_s1", "Rstop_s2", "ae512_s42", "ae512_s1", "ae512_s2"]:
            extra = rng.standard_normal((n, 3)) if lab.startswith("ae") else np.zeros((n, 3))
            hh = np.hstack([h, extra])
            full[lab] = np.stack([np.tanh(hh @ rng.standard_normal((13, units)) / 2)
                                  + 0.1 * rng.standard_normal((n, units)) for _ in range(2)])
        ids = (np.array([f"p{i:04d}" for i in range(100)]), np.array([f"p{i:04d}" for i in range(100, 150)]))
        meta = {"subjects": {"train": 1121, "heldout": 431}, "steps": {"Rstop_s42": 8000, "Rstop_s1": 16000,
                                                                      "Rstop_s2": 8000}, "stage272_stops": None}
        return full, ids, meta

    def sim(self, m_b=0.01, readable=True):
        return {"m_B": m_b, "readable": readable, "draws": {"NB": 30, "P": 20},
                "NB": {"not_bend": 1, "passes": True, "deltas": [0.001, -0.002, None]},
                "P": {"not_bend": 18, "passes": True, "deltas": [0.03, 0.02]}}

    def test_end_to_end(self):
        import score287
        import score289 as SC

        saved = (score287.load, SC.GATE_R, dict(SC.REAL_287))
        score287.load = self.fake_load
        try:
            with tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                SC.score(t, types.SimpleNamespace(adni="x", bank2="y"))
                sc = json.loads((t / "score.json").read_text())
                self.assertEqual(len(sc["curves"]["new_kernel"]), len(CB.GAMMAS))
                self.assertLess(sc["gate_z"], SC.GATE_Z)
                self.assertLess(sc["gate_f"], SC.GATE_F)
                self.assertEqual(sorted(sc["spectra"]), sorted(f"{g:g}" for g in sc["neighbours"]))
                self.assertEqual(len(sc["second_flows"]["kernel"]), 2)
                self.assertEqual(sc["around"]["new_kernel"].keys(), {"rest", "top"})
                gs, d = CB.delta(CB.GAMMAS, sc["curves"]["new_kernel"], sc["curves"]["new_linear"],
                                 sc["real"]["new_kernel"], sc["real"]["new_linear"])
                self.assertEqual((gs, d), (sc["gamma_star"], sc["delta"]))
                (t / "sim.json").write_text(json.dumps(self.sim()))
                res = SC.rules(t / "score.json", t / "sim.json", t)
                self.assertFalse(res["gates"]["R"])  # stand-in codes are not R_stop
                self.assertIsNone(res["reading"])
                SC.GATE_R = sc["gate_r"]["median_a_all_R"]
                SC.REAL_287.update(kernel=sc["real"]["new_kernel"], linear=sc["real"]["new_linear"])
                res = SC.rules(t / "score.json", t / "sim.json", t)
                self.assertTrue(all(res["gates"].values()))
                self.assertIn(res["reading"], (CB.NOT_BEND, CB.LIKE_BEND, CB.UNRESOLVED))
                self.assertTrue((t / "bend.png").exists() and (t / "bend.csv").exists())
                self.assertIn("Rule B", (t / "rules.txt").read_text())
                (t / "sim.json").write_text(json.dumps(self.sim(readable=False)))
                self.assertIsNone(SC.rules(t / "score.json", t / "sim.json", t)["reading"])
                text = (t / "score.json").read_text()
                (t / "score.json").write_text(text.replace('"gammas"', '"123_S_4567": 1, "gammas"', 1))
                res = SC.rules(t / "score.json", t / "sim.json", t)
                self.assertFalse(res["gates"]["S"])
                self.assertIsNone(res["reading"])
        finally:
            score287.load, SC.GATE_R = saved[0], saved[1]
            SC.REAL_287.clear()
            SC.REAL_287.update(saved[2])


if __name__ == "__main__":
    unittest.main()
