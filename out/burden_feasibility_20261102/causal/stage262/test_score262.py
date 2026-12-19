"""Tests for stage 262's scorer (score262.py). Torch-free; stand-in data only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage262 && \
        PYTHONPATH=.:../stage244:. ~/miniconda3/envs/monai_env/bin/python -m unittest test_score262.py
"""

import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
for d in ("stage221", "stage242", "stage244"):
    sys.path.insert(0, str(HERE.parent / d))
import noise242 as N242  # noqa: E402
import noise244 as N244  # noqa: E402
import posthoc221_world as PW  # noqa: E402
import score244 as S244  # noqa: E402

import score262 as X  # noqa: E402

AP = S244.AP


class Copies(unittest.TestCase):
    """Each copied function gives its original's values."""

    def test_constants(self):
        self.assertEqual(X.CONDITIONS, tuple(N242.CONDITIONS))
        self.assertEqual(X.SD, N242.T.SD)
        self.assertEqual(X.HIDDEN, 64)

    def test_standardize_and_m_e(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, N242.N, 12)) * rng.uniform(0.5, 3, 12) + 2
        x[:, :, 3] = 1.0  # a constant unit
        for a, b in zip(X.standardize(x[:, :100], x[:, 100:]), N242.WE.standardize(x[:, :100], x[:, 100:])):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(X.m_e(x, N242.N_FIT), N242.m_e(x)):
            np.testing.assert_array_equal(a, b)

    def test_generators(self):
        rng = np.random.default_rng(2)
        np.testing.assert_array_equal(X.latents(50, [X.SD] * 4, "uniform", np.random.default_rng(3)),
                                      N242.T.latents(50, [X.SD] * 4, "uniform", np.random.default_rng(3)))
        self.assertEqual(X.phase_scale([X.SD] * 4, 1.5), N242.T.phase_scale([X.SD] * 4, 1.5))
        c = N242.T.latents(N244.N, [X.SD] * 7, "gaussian", rng)
        ours = X.sine_views(c, 32, 7, 0.75, 0.2, N244.FEW, np.random.default_rng(4))
        theirs = N244.views("F", c, 32, 7, 0.75, 0.2, np.random.default_rng(4))
        np.testing.assert_array_equal(ours[0], theirs[0])
        for a, b in zip(ours[1], theirs[1]):
            np.testing.assert_array_equal(a, b)
        f, parts = theirs
        for a, b in zip(X.matched(f, parts, 0.2, N244.N_FIT), N244.matched(f, parts, 0.2)):
            np.testing.assert_array_equal(a, b)

    def test_tanh_map_is_stage_221s(self):
        for k, curvature, seed in ((4, 2.0, 0), (16, 1.0, 5)):
            tr, ho = PW.world(k, curvature, 0.0, seed)  # no view noise: both views are the map
            f = X.tanh_map(PW.N_TR + PW.N_HO, k, PW.UNITS, curvature, np.random.default_rng(seed))
            np.testing.assert_array_equal(f, np.concatenate([tr, ho], axis=1)[0])

    def test_route_is_stage_244s(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(6)
            ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(90)])
            code = rng.normal(size=(2, 90, 7)).astype(np.float32)
            path = Path(tmp) / "c.npz"
            np.savez(path, code_train=code[:, :50], code_val=code[:, 50:70], code_test=code[:, 70:],
                     ids_train=ids[:50], ids_val=ids[50:70], ids_test=ids[70:])
            keep = set(ids[::3]) | set(ids[1::3])
            x, counts = X.rows_of(path, keep)
            m, e = X.m_e(x, counts["train"])
            _, c244, m244, e244, _ = S244.load(path, keep)
            self.assertEqual((counts["train"], counts["val"] + counts["test"]), (c244["fit"], c244["read"]))
            np.testing.assert_allclose(m, m244, rtol=0, atol=1e-12)
            np.testing.assert_allclose(e, e244, rtol=0, atol=1e-12)


class Pieces(unittest.TestCase):
    def test_t_at(self):
        rng = np.random.default_rng(7)
        m = rng.normal(size=(300, 6))
        dist = S244.distance_matrix(m)
        every = np.arange(300)
        self.assertEqual(X.t_at(dist, every, 300), S244.twonn_rows(dist, every))
        self.assertEqual(X.t_at(dist, every, 100), X.t_at(dist, every, 100))  # the draws are fixed
        self.assertTrue(all(len(set(d)) == 100 for d in X.draws(300, 100)))

    def test_choose_r_matches_the_pilot(self):
        with mock.patch.multiple(X, UNITS=32):
            r, seen = X.choose_r("sine", 6.0, 150, 200, 0.2)
            prs = {int(k): v for k, v in seen.items()}
            self.assertTrue(all(abs(prs[r] - 6.0) <= abs(v - 6.0) for k, v in prs.items() if abs(k - r) == 1))
            self.assertLess(prs[min(prs)], prs[max(prs)])

    def test_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank"
            bank.mkdir()
            rows = [(1, "SABRE"), (-1, "EPAD"), (0, "ADNI2_Baseline"), (2, "POPPY")]
            with open(bank / "manifest.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["row", "folder"])
                w.writerows(rows)
            self.assertEqual(X.sources_of(tmp), ["ADNI", "SABRE", "POPPY"])


def world_rows(t_by_d, g_by_d, n=20, spread=0.3, families=X.FAMILIES):
    rng = np.random.default_rng(8)
    rows = []
    for f in families:
        for d in X.DIMS:
            for wi in range(n):
                t = t_by_d[d] + spread * rng.normal()
                g = g_by_d[d] + spread * rng.normal()
                rows.append({"family": f, "d": d, "world": wi, "T": {"all": t, "sabre_all": t}, "G": g, "G_S": g})
    return rows


class Rules(unittest.TestCase):
    T_BY_D = {10: 9.0, 15: 12.0, 20: 14.0, 30: 18.0, 45: 22.0}
    G_BY_D = {10: 0.5, 15: 1.0, 20: 1.6, 30: 3.0, 45: 4.5}

    def test_unmeasured_when_worlds_do_not_separate(self):
        rows = world_rows(self.T_BY_D, {d: 1.0 for d in X.DIMS})
        self.assertEqual(X.r262(12.0, 1.0, rows, "all", "G")["word"], "unmeasured at this number of people")
        flat = world_rows({d: 12.0 for d in X.DIMS}, self.G_BY_D)
        self.assertEqual(X.r262(12.0, 1.0, flat, "all", "G")["word"], "unmeasured at this number of people")

    def test_the_ceiling_and_its_width(self):
        rows = world_rows(self.T_BY_D, self.G_BY_D)
        res = X.r262(18.0, 3.0, rows, "all", "G")
        self.assertEqual(res["word"], "the ceiling")
        self.assertEqual(res["width"], [30])
        self.assertEqual(X.r262(40.0, 9.0, rows, "all", "G")["width"], "above 45")

    def test_about_15_stands_and_unclear(self):
        rows = world_rows(self.T_BY_D, self.G_BY_D)
        self.assertEqual(X.r262(12.1, 1.0, rows, "all", "G")["word"], "about 15 stands")
        self.assertEqual(X.r262(5.0, 1.0, rows, "all", "G")["word"], "unclear")  # G like 15, T below every world

    def test_rule_k(self):
        e = {"42": {"T_pooled": 15.0, "cohorts": {c: {"T_pooled_n": 12.5} for c in X.COHORTS}}}
        self.assertEqual(X.rule_k(e)["word"], "cohorts add")
        e["42"]["T_pooled"] = 14.4
        self.assertEqual(X.rule_k(e)["word"], "cohorts do not add")


N_TR, N_VA, N_TE = 200, 60, 60
EXTRA = [("ADNI_MRI", 20), ("SABRE", 80), ("EPAD", 50), ("PREVENTAD", 45), ("POPPY", 25)]
SMALL = {"DRAWS": 5, "CURVE_N": (60, 120, 240), "G_FROM": 120, "POOLED_N": 40, "SABRE_N": (30, 60), "ADNI_N": (30,), "WORLDS": 4,
         "UNITS": 64}


def stand_in(root, rng):
    """The cluster's adni/ layout: manifest and anchors (every tenth subject of each split not kept), stand-in c512
    exports, E512 codes (a sine world of D = 10) and the extra bank's manifest. IDs shaped like ADNI's."""
    n_extra = sum(k for _, k in EXTRA)
    n = N_TR + N_VA + N_TE
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(n)])
    for rel in (X.MANIFEST, X.ANCHORS, X.EXTRA + "/bank/manifest.csv"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
    with open(root / X.MANIFEST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "excluded", "t1_file", "flair_file"])
        w.writerows([s, 0, f"{s}_t1.nii.gz", f"{s}_flair.nii.gz"] for s in ids)
    with open(root / X.ANCHORS, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "t1_file", "flair_file", "pair_gap_days"])
        w.writerows([s, f"{s}_t1.nii.gz", f"{s}_flair.nii.gz", 400 if i % 10 == 9 else 3] for i, s in enumerate(ids))
    with open(root / X.EXTRA / "bank" / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "folder"])
        row = 0
        for folder, k in EXTRA:
            for _ in range(k):
                w.writerow([row, folder])
                row += 1
        w.writerow([-1, "SABRE"])  # a dropped scan
    splits = {"train": slice(0, N_TR), "val": slice(N_TR, N_TR + N_VA), "test": slice(N_TR + N_VA, n)}

    def write(path, x, extra=None, gate=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"code_{s}": x[:, sl].astype(np.float32) for s, sl in splits.items()}
        arrays.update({f"ids_{s}": ids[sl] for s, sl in splits.items()})
        if extra is not None:
            arrays["code_extra"] = extra.astype(np.float32)
        np.savez(path, **arrays)
        if gate is not None:
            path.with_suffix(".json").write_text(json.dumps({"gate_x": {"passes": gate, "views": []}}))

    for s in X.SEEDS:
        f, parts = X.world_views("sine", 14, 100 + s, n, 0.2, 8, units=32)
        write(root / X.C512.format(s), np.stack([f + p for p in parts]))
        f, parts = X.world_views("sine", 10, 200 + s, n + n_extra, 0.2, 8, units=SMALL["UNITS"])
        x = np.stack([f + p for p in parts])
        write(root / X.CODES.format(s), x[:, :n], extra=x[:, n:], gate=True)
    return ids


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.ids = stand_in(root, np.random.default_rng(9))
        cls.patch = mock.patch.multiple(X, **SMALL)
        cls.patch.start()
        out = root / "score.json"
        X.score(out, root, jobs=1)
        cls.text = out.read_text()
        cls.sc = json.loads(cls.text)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.tmp.cleanup()

    def test_score(self):
        sc = self.sc
        kept_new = (N_VA + N_TE) - (N_VA + N_TE) // 10
        self.assertEqual(sc["keep"], (N_TR + N_VA + N_TE) - (N_TR + N_VA + N_TE) // 10)
        for s in X.SEEDS:
            r = sc["e512"][str(s)]
            self.assertEqual(r["n"], kept_new + sum(k for _, k in EXTRA))
            self.assertEqual(r["cohorts"]["ADNI"]["n"], kept_new + 20)
            self.assertEqual({c: r["cohorts"][c]["n"] for c in ("SABRE", "EPAD", "PREVENTAD", "POPPY")},
                             {"SABRE": 80, "EPAD": 50, "PREVENTAD": 45, "POPPY": 25})
            self.assertNotIn("T_pooled_n", r["cohorts"]["POPPY"])
        self.assertEqual(len(sc["worlds"]["rows"]), len(X.FAMILIES) * len(X.DIMS) * SMALL["WORLDS"])
        self.assertEqual(set(sc["worlds"]["r"]), set(X.FAMILIES))
        self.assertFalse(any(i in self.text for i in self.ids[:5]))
        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", self.text))

    def test_worlds_match_the_noise(self):
        w = self.sc["worlds"]
        for row in w["rows"]:
            self.assertLess(abs(row["nu"] - w["nu"]), 5e-4)

    def test_known_width_reads_nearest_its_worlds(self):
        # the stand-in E512 is a sine world of D = 10: its T(all) lies nearer the D = 10 worlds than the D = 45 ones
        t = X.seed_median(self.sc["e512"], lambda r: r["T"]["all"])
        sine = X.by_dim(self.sc["worlds"]["rows"], "sine", lambda r: r["T"]["all"])
        self.assertLess(abs(t - np.median(sine[10])), abs(t - np.median(sine[45])))
        self.assertLess(np.median(sine[10]), np.median(sine[45]))

    def test_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "score.json"
            path.write_text(self.text)
            self.assertEqual(X.rules(path)["reading"], "not read (a gate fails)")  # stage 244's real values
            own = {s: self.sc["gate_g"][str(s)]["t_m"] for s in X.SEEDS}
            with mock.patch.object(X, "GATE_G", own):
                v = X.rules(path, Path(tmp) / "rules.txt", Path(tmp) / "rules.json")
                self.assertTrue(v["reading"].startswith(("unmeasured", "the ceiling", "about 15", "unclear")))
                self.assertIn(v["rule_k"]["word"], ("cohorts add", "cohorts do not add"))
                self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("Stage 262"))
                bad = json.loads(self.text)
                bad["gate_x"]["1"]["gate_x"]["passes"] = False
                path.write_text(json.dumps(bad))
                self.assertEqual(X.rules(path)["reading"], "not read (a gate fails)")


if __name__ == "__main__":
    unittest.main()
