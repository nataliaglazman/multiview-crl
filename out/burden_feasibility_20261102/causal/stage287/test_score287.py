"""Tests for stage 287's core (core287.py), noise check (sim287.py) and scorer (score287.py). Stand-in data only (no ADNI
data).

    cd out/burden_feasibility_20261102/causal/stage287 && PYTHONPATH=.:../stage222 OMP_NUM_THREADS=2 \
        ~/miniconda3/envs/monai_env/bin/python -m unittest test_score287

score() runs end to end on stand-in codes, labels, acquisition and scans (the cluster's loaders replaced by stand-ins
in their formats); rules() then reads its output and draws the figures.
"""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import core287 as C
import seed_stability as S
import sim287 as SIM

N_TRAIN, N_NEW = 200, 100
N = N_TRAIN + N_NEW
UNITS = 70
IDS = np.array([f"S{i:04d}" for i in range(N)])


def toy_codes(rng, planted=True, units=UNITS, shared=10, extra=2):
    """R and A codes (2 views, N people) of `shared` factors; R also holds `extra` planted factors."""
    z = rng.standard_normal((N, shared)) * np.linspace(1.5, 0.5, shared)
    x = rng.standard_normal((N, extra)) * 1.5
    codes = {}
    for arm, labs in (("R", [f"Rstop_s{s}" for s in C.SEEDS]), ("A", [f"ae512_s{s}" for s in C.SEEDS])):
        for lab in labs:
            views = []
            for _ in C.VIEWS:
                h = np.column_stack([z, x]) if (arm == "R" and planted) else z
                w = rng.standard_normal((h.shape[1], units)) / np.sqrt(h.shape[1])
                views.append(np.tanh(h @ w * 1.2 + rng.standard_normal(units) * 0.3)
                             + 0.05 * rng.standard_normal((N, units)))
            codes[lab] = np.stack(views)
    return codes, z, x


class TestCore(unittest.TestCase):
    def test_trace_equals_a_difference(self):
        rng = np.random.default_rng(0)
        y = rng.standard_normal((N, 6))
        p_own = [y + 0.3 * rng.standard_normal(y.shape) for _ in range(2)]
        p_oth = [y + 0.8 * rng.standard_normal(y.shape) for _ in range(3)]
        train, new = np.arange(N_TRAIN), np.arange(N_TRAIN, N)
        d = C.directions(y, p_own, p_oth, train, new)
        a_own = np.mean([S.scores(y[train], p[train])["a"] for p in p_own])
        a_oth = np.mean([S.scores(y[train], p[train])["a"] for p in p_oth])
        self.assertAlmostEqual(d["trace_G"], a_own - a_oth, places=10)
        self.assertAlmostEqual(float(np.sum(d["eig"])) / 6, a_own - a_oth, places=10)

    def test_direction_found(self):
        """A direction only the own seeds predict comes first, with a large new-people G; the rest near 0."""
        rng = np.random.default_rng(1)
        f = rng.standard_normal((N, 5))
        mix = np.linalg.qr(rng.standard_normal((5, 5)))[0]
        y = f @ mix
        p_own = [y + 0.1 * rng.standard_normal(y.shape) for _ in range(2)]
        p_oth = []
        for _ in range(3):
            g = f.copy()
            g[:, 0] = rng.standard_normal(N)  # the other code cannot predict factor 0
            p_oth.append(g @ mix + 0.1 * rng.standard_normal(y.shape))
        train, new = np.arange(N_TRAIN), np.arange(N_TRAIN, N)
        d = C.directions(y, p_own, p_oth, train, new)
        self.assertGreater(d["G"][0], 0.8)
        self.assertLess(np.abs(d["G"][1:]).max(), 0.1)
        r = abs(np.corrcoef(d["scores"][new, 0], f[new, 0])[0, 1])
        self.assertGreater(r, 0.95)
        self.assertGreater(abs(np.corrcoef(d["part"][new, 0], f[new, 0])[0, 1]), 0.6)

    def test_rules(self):
        self.assertEqual(C.rule_u(0.05, 0.01, 0.09, 0.03), "holds")
        self.assertEqual(C.rule_u(0.05, -0.01, 0.09, 0.03), "unresolved")
        self.assertEqual(C.rule_u(0.02, -0.5, 0.5, 0.03), "no difference")
        self.assertEqual(C.rule_u(-0.05, -0.09, -0.01, 0.03), "other predicts better")
        self.assertEqual(C.rule_u(0.03, 0.001, 0.05, 0.03), "holds")
        self.assertEqual(C.margin([0.001, -0.002]), 0.03)
        self.assertAlmostEqual(C.margin(np.linspace(-0.1, 0.1, 201)), 0.095, places=6)
        self.assertEqual(C.theta_of([0.01, 0.02]), 0.05)
        self.assertEqual(C.count([0.2, 0.05, 0.049], 0.05), 2)
        self.assertEqual(C.n_of([0, 0, 1, 1, 1, 2]), 1.0)
        self.assertEqual(C.n_of([0, 0, 0, 1, 1, 1]), 0.5)

    def test_match(self):
        rng = np.random.default_rng(2)
        ref = rng.standard_normal((N, 3))
        cand = np.column_stack([rng.standard_normal(N), -ref[:, 2], ref[:, 0], rng.standard_normal(N), ref[:, 1]])
        j, sg, ar = C.match(ref, cand + 0.01 * rng.standard_normal(cand.shape), np.arange(N))
        self.assertEqual(list(j), [2, 4, 1])
        self.assertEqual(list(sg), [1, 1, -1])
        self.assertTrue(np.all(ar > 0.99))

    def test_map_accumulator(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((90, 40))
        u = rng.standard_normal((90, 3)) + x[:, :3]
        acc = C.MapAccumulator(40, 3)
        for i in range(0, 90, 32):
            acc.add(x[i:i + 32], u[i:i + 32])
        r = acc.r()
        for c in range(3):
            for v in (0, 1, 2, 17):
                self.assertAlmostEqual(r[c, v], np.corrcoef(x[:, v], u[:, c])[0, 1], places=10)
        np.testing.assert_allclose(acc.mean(), x.mean(0))

    def test_bank_to_mni(self):
        self.assertEqual(C.bank_to_mni((3, 0, 3)), (-89.5, -113.5, -71.5))
        self.assertEqual(C.bank_to_mni((48, 48, 48)), (0.5, -17.5, 18.5))

    def test_peaks_edge_spread(self):
        vol = np.zeros((12, 12, 12))
        mask = np.zeros_like(vol, bool)
        mask[1:11, 1:11, 1:11] = True
        vol[5, 5, 5], vol[5, 6, 5], vol[9, 9, 9] = 0.9, 0.8, -0.5
        p = C.peaks(vol, mask, n=3, sep=2)
        self.assertEqual(p[0][0], [5, 5, 5])
        self.assertEqual(p[1][0], [9, 9, 9])
        self.assertAlmostEqual(p[1][2], -0.5)
        es, shell = C.edge_share(vol, mask)
        self.assertGreater(shell, 0.3)
        self.assertGreater(es, 0.0)
        self.assertLess(C.spread(vol, mask), 0.01)
        self.assertAlmostEqual(C.spatial_r(vol, vol, mask), 1.0)

    def test_ridge_r2_constant_columns(self):
        """A one-hot column that is constant on the fitting rows must not blow up the held rows."""
        rng = np.random.default_rng(4)
        x = np.zeros((N, 4))
        x[np.arange(N), rng.integers(0, 3, N)] = 1
        x[-1] = [0, 0, 0, 1]  # a site only one held-out person has
        y = x[:, :3] @ np.array([1.0, -1.0, 0.5]) + 0.1 * rng.standard_normal(N)
        folds = S.fold_list(N)
        r2 = C.ridge_r2(x, y[:, None], folds, np.arange(N_TRAIN, N))
        self.assertGreater(r2[0], 0.9)

    def test_g_point_and_boot(self):
        rng = np.random.default_rng(5)
        codes, _, _ = toy_codes(rng)
        arms = {"R": [f"Rstop_s{s}" for s in C.SEEDS], "A": [f"ae512_s{s}" for s in C.SEEDS]}
        train, new = np.arange(N_TRAIN), np.arange(N_TRAIN, N)
        tg = C.targets(codes, train, C.K)
        labs = arms["R"] + arms["A"]
        ys, preds = C.cross_fits(codes, {p: [t for t in labs if t != p] for p in labs}, tg, S.fold_list(N),
                                 readouts=("linear", "kernel"))
        a_new = C.view_mean(C.pair_a(ys, preds, new, C.K))
        g, n_own, n_cross = C.g_point(a_new, arms["R"], arms["A"])
        self.assertEqual((n_own, n_cross), (6, 9))
        self.assertGreater(g, 0.03)  # R holds two planted factors A lacks
        ga, _, _ = C.g_point(a_new, arms["A"], arms["R"])
        self.assertLess(abs(ga), g)
        boots = C.g_boot(ys, preds, new, S.counts_of(N_NEW, 50, 1), arms["R"], arms["A"], C.K)
        self.assertEqual(boots.shape, (50,))
        self.assertGreater(np.percentile(boots, 2.5), 0)


class TestSim(unittest.TestCase):
    def test_small_draws(self):
        """sim287's draw end to end at a small size: alike codes read near 0; planted factors read in R and are
        recovered by the top directions."""
        with mock.patch.multiple(SIM, N=N, N_TRAIN=N_TRAIN, LATENT=8, OWN=6, UNITS=UNITS):
            folds = S.fold_list(N)
            counts = S.counts_of(N_NEW, 100, C.BOOT_SEED)
            d0 = SIM.one_draw(11, 0.1, "N0", counts, folds)
            dp = SIM.one_draw(12, 0.1, "P", counts, folds)
            dc = SIM.one_draw(13, 0.1, "curve", counts, folds)
        self.assertLess(abs(d0["G_R"]["G"]), 0.03)
        self.assertGreater(dp["G_R"]["G"], 0.05)
        self.assertLess(abs(dp["G_A"]["G"]), dp["G_R"]["G"])  # at this small size R's extra factors tangle its units
        self.assertEqual(len(dp["recovery"]), 2)
        self.assertGreater(min(dp["recovery"]), 0.6)
        self.assertEqual(len(d0["cases"]), 12)
        self.assertIn("G_R", dc)
        with tempfile.TemporaryDirectory() as tmp:
            parts = []
            for i, d in enumerate([d0, dp, dc]):
                p = Path(tmp) / f"part{i}.json"
                p.write_text(json.dumps([d]))
                parts.append(str(p))
            out = SIM.summary(str(Path(tmp) / "sim.json"), parts)
        self.assertGreaterEqual(out["m"], 0.03)
        self.assertGreaterEqual(out["theta"], 0.05)
        self.assertIn("passes", out["P"])
        self.assertIn("G_R", out["curve"])

    def test_world_plants_only_in_r(self):
        with mock.patch.multiple(SIM, N=60, N_TRAIN=40, LATENT=4, OWN=3, UNITS=10):
            codes, extra = SIM.world(1, 0.1, "P")
            self.assertEqual(extra.shape, (60, SIM.PLANT))
            self.assertEqual(codes["R_s42"].shape, (2, 60, 10))
            codes0, extra0 = SIM.world(1, 0.1, "N0")
            self.assertIsNone(extra0)


def fake_modules(rng, n_vox_side=8):
    """Stand-ins for swap_tests, residual and score281 (clinical labels) in their formats."""
    sw = types.ModuleType("swap_tests")
    sites = rng.integers(0, 6, N)
    sw.acquisition_table = lambda manifest, anchors, all_ids: {
        s: np.eye(6)[sites[i]] for i, s in enumerate(all_ids) if i % 17}
    res = types.ModuleType("residual")
    res.standard = lambda image, mask: (image[mask] - image[image != 0].mean()) / image[image != 0].std()
    p281 = types.ModuleType("score281")
    lab_vals = rng.standard_normal((N, 3))

    def clinical_labels(a, all_ids, train_ids):
        values = {s: {"mmse": float(lab_vals[i, 0]), "age": float(lab_vals[i, 1])} for i, s in enumerate(all_ids)}
        for i, s in enumerate(all_ids):
            if i % 3 == 0:
                values[s]["gfap"] = float(lab_vals[i, 2])
        return values, {"mmse": "cognition and diagnosis", "age": "vascular and person",
                        "gfap": "fluids and PET"}, {}, {"142": {"main": N}}

    p281.clinical_labels = clinical_labels
    return {"swap_tests": sw, "residual": res, "score281": p281}


class TestScorer(unittest.TestCase):
    def test_score_and_rules_end_to_end(self):
        import score287 as P

        rng = np.random.default_rng(7)
        codes, z, x = toy_codes(rng, extra=1)
        twins = {f"ae512_s{s}@untrained": rng.standard_normal((2, N, UNITS)) for s in C.SEEDS}
        image = np.concatenate([codes["ae512_s42"][:, :, :40], rng.standard_normal((2, N, 24))], axis=2)
        full = dict(codes)
        full.update(twins)
        full["image"] = image
        for arm in P.ARMS:
            full[P.JOINED[arm]] = np.concatenate([full[lab] for lab in P.ARMS[arm]], axis=2)
        ids = (IDS[:N_TRAIN], IDS[N_TRAIN:])
        meta = {"subjects": {"train": 1121, "heldout": 431}, "steps": {f"Rstop_s{s}": P.STOPS[s] for s in C.SEEDS},
                "units": {k: int(v.shape[2]) for k, v in full.items()},
                "stage272_stops": {str(s): P.STOPS[s] for s in C.SEEDS}}
        side = 8
        vol = rng.standard_normal((N, side, side, side)) * 0.1 + 1.0
        vol[:, 2:5, 2:5, 2:5] += 0.5 * x[:, 0][:, None, None, None]  # the planted factor shows in one corner
        vol[:, 0, :, :] = 0.0
        fs = {"rows": np.arange(0, N, 2), "names": ["ST1SV", "ST2SV"],
              "whole": np.column_stack([x[::2, 0], z[::2, 0]]) + 0.1 * rng.standard_normal((N // 2, 2)),
              "own": rng.standard_normal((N // 2, 2)), "log_icv": rng.standard_normal(N // 2),
              "readable": {"ST1SV": "planted volume", "ST2SV": "first shared volume"}}
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank"
            bank.mkdir()
            splits = {"train": slice(0, N_TRAIN), "val": slice(N_TRAIN, N_TRAIN + 60), "test": slice(N_TRAIN + 60, N)}
            for split, sl in splits.items():
                for view in ("t1", "flair"):
                    np.save(bank / f"{split}_{view}.npy", vol[sl].astype(np.float16))
                np.save(bank / f"{split}_ids.npy", IDS[sl])
            out = Path(tmp) / "out"
            args = SimpleNamespace(adni=tmp, bank2=str(bank), anchors="", freesurfer="", manifest="")
            with mock.patch.dict(sys.modules, fake_modules(rng)), \
                    mock.patch.object(P, "load", lambda a: (full, ids, meta)), \
                    mock.patch.object(P, "freesurfer_targets", lambda a, ids_: fs), \
                    mock.patch.object(P, "maps", wraps=P.maps):
                P.score(str(out), args)
            sc = json.loads((out / "score.json").read_text())
            self.assertEqual(sc["G"]["R"]["pairs"], [6, 9])
            self.assertGreater(sc["G"]["R"]["G"], 0.03)
            self.assertEqual(len(sc["cases"]), 12)
            self.assertEqual(len(sc["mapped"]["R"]["T1"]), 3)
            self.assertIn("R_T1_d1_part", sc["maps"])
            self.assertIn("log ICV", sc["names"]["labels"])
            self.assertNotIn("gfap", sc["names"]["labels"])  # 34 held-out people: under MIN_HELD
            mp = np.load(out / "maps.npz")
            self.assertEqual(mp["R_T1_d1_part_all"].shape, (side, side, side))
            self.assertIn("R_FLAIR_pc1_new", mp.files)
            self.assertNotIn("R_T1_d1_part_s42_all", mp.files)
            # the planted factor's map peaks in the corner where it shows
            peak = sc["maps"]["R_T1_d1_part"]["peaks"][0][0]
            self.assertTrue(all(2 <= c <= 4 for c in peak), peak)
            sim = {"m": 0.03, "theta": 0.05, "P": {"passes": True}}
            (Path(tmp) / "sim.json").write_text(json.dumps(sim))
            # gate T fails on these stand-in people unless they are the bank's
            res = P.rules(str(out / "score.json"), str(Path(tmp) / "sim.json"), str(out / "maps.npz"))
            self.assertTrue(res["gates"]["T"]["passes"])
            self.assertFalse(res["gates"]["R"]["passes"])  # stand-in codes do not reproduce stage 272's a
            with mock.patch.object(P, "GATE_R", sc["gate_r"]["median_a_all_R"]):
                res = P.rules(str(out / "score.json"), str(Path(tmp) / "sim.json"), str(out / "maps.npz"))
            self.assertTrue(all(g["passes"] for g in res["gates"].values()))
            self.assertEqual(res["U_R"]["word"], "holds")
            self.assertGreaterEqual(res["D_R"]["n"], 1)
            for f in ("rules.txt", "rules.json", "maps_R.png", "maps_A.png", "maps_pc1.png", "maps_peaks.csv",
                      "spectrum.png", "spectrum.csv"):
                self.assertTrue((out / f).exists(), f)
            # gate S: an ID in the score refuses the read
            bad = json.loads((out / "score.json").read_text())
            bad["note"] = "123_S_4567"
            (out / "bad.json").write_text(json.dumps(bad))
            self.assertFalse(P.gate_s(out / "bad.json"))
            sim_fail = {"m": 0.03, "theta": 0.05, "P": {"passes": False}}
            (Path(tmp) / "sim_fail.json").write_text(json.dumps(sim_fail))
            with mock.patch.object(P, "GATE_R", sc["gate_r"]["median_a_all_R"]):
                res = P.rules(str(out / "score.json"), str(Path(tmp) / "sim_fail.json"))
            self.assertFalse(res["gates"]["N"]["passes"])
            self.assertNotIn("U_R", res)

    def test_plan(self):
        import score287 as P

        plan = P.plan_of()
        for lab in P.R_LABS + P.A_LABS:
            self.assertEqual(len(plan[lab]), 5)
            self.assertNotIn(lab, plan[lab])
        for t in P.TWINS + [P.IMAGE]:
            self.assertEqual(sorted(plan[t]), sorted(P.R_LABS + P.A_LABS))
        self.assertEqual(plan["ae512_joined"], P.R_LABS)
        self.assertEqual(plan["Rstop_joined"], P.A_LABS)


if __name__ == "__main__":
    unittest.main()
