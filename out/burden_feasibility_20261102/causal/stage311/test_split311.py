"""Stage 311's tests (rules in causal/stage311/NOTES.md). Made-up data only.

    PYTHONPATH=.:../stage207 python -m unittest -q test_split311
"""

import json
import re
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

import score311 as Z
import split311 as X

RNG = np.random.default_rng


def small_codes(rng, n_tr, n_new, fine_con=0.0, both=0.0, units=12):
    """Four kinds of small codes: common content everywhere; detail both 1 mm models hold; detail only C1 holds."""
    n = n_tr + n_new
    c, b, f = rng.standard_normal((n, 4)), rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
    out = {}
    for kind in ("C1", "A1", "C2", "A2"):
        out[kind] = {}
        for s in X.SEEDS:
            views = []
            for _ in range(2):
                z = c @ rng.standard_normal((4, units)) + 0.3 * rng.standard_normal((n, units))
                for share, who, latent in ((both, ("C1", "A1"), b), (fine_con, ("C1",), f)):
                    if share and kind in who:
                        t = latent @ np.linalg.qr(rng.standard_normal((units, 2)))[0].T
                        z = z + np.sqrt(share / (1 - share) * X.ss(z) / X.ss(t)) * t
                views.append(X.standardized(z[:n_tr], z[n_tr:]))
            out[kind][s] = (np.stack([v[0] for v in views]), np.stack([v[1] for v in views]))
    return out


class Reader(unittest.TestCase):
    def test_same_as_stage_188(self):
        import memorisation as M

        rng = RNG(1)
        x, xn = rng.standard_normal((203, 9)), rng.standard_normal((50, 9))
        y = np.tanh(x @ rng.standard_normal((9, 5))) + 0.5 * rng.standard_normal((203, 5)) + 2
        labels = M.fold_labels(203)
        self.assertTrue(np.array_equal(labels, X.fold_labels(203)))
        a, b, h = M.shared_part(x, y, xn, labels)
        c, d, g = X.predict(x, y, xn, labels, X.GRID207)
        self.assertEqual((h["gamma"], h["alpha"]), g)
        self.assertLess(max(np.abs(a - c).max(), np.abs(b - d).max()), 1e-9)

    def test_held_folds_do_not_leak(self):
        rng = RNG(2)
        x, y = rng.standard_normal((150, 4)), rng.standard_normal((150, 3))
        labels = X.fold_labels(150)
        grid = ((0.25,), (0.3,))
        a = X.predict(x, y, x[:5], labels, grid)[0]
        y2 = y.copy()
        y2[labels == 0] += 100 * rng.standard_normal((int((labels == 0).sum()), 3))
        b = X.predict(x, y2, x[:5], labels, grid)[0]
        self.assertLess(np.abs(a[labels == 0] - b[labels == 0]).max(), 1e-8)
        self.assertGreater(np.abs(a[labels == 1] - b[labels == 1]).max(), 1e-3)


class Split(unittest.TestCase):
    def run_one(self, **kw):
        codes = small_codes(RNG(3), 400, 200, **kw)
        labels, counts = X.fold_labels(400), X.resample_counts(200, 50)
        return [X.study(codes, "C1", "A1", ("C2", "A2"), s, 0, labels, counts)[0] for s in X.SEEDS]

    def test_parts_add_up_and_land_in_the_right_place(self):
        for kw, check in (({"both": 0.2}, lambda g: g["only"][0] < 0.03 and g["both"][0] > 0.12),
                          ({"fine_con": 0.2}, lambda g: g["only"][0] > 0.12 and g["both"][0] < 0.03)):
            for g in self.run_one(**kw):
                self.assertAlmostEqual(sum(g[k][0] for k in ("coarse", "both", "only", "rest")), 1.0, places=10)
                self.assertTrue(np.allclose(sum(g[k][1] for k in ("coarse", "both", "only", "rest")), 1.0))
                self.assertTrue(check(g), {k: v[0] for k, v in g.items()})

    def test_control_separates_the_model_from_the_run(self):
        planted = np.median([g["excess"][0] for g in self.run_one(fine_con=0.2)])
        empty = np.median([g["excess"][0] for g in self.run_one(both=0.2)])
        self.assertGreater(planted, 0.1)
        self.assertLess(abs(empty), 0.03)

    def test_over_seeds(self):
        per = {(s, v): (i + v / 10, np.full(3, i + v / 10)) for i, s in enumerate(X.SEEDS) for v in range(2)}
        point, boot, seeds = X.over_seeds(per)
        self.assertAlmostEqual(point, 1.05)
        self.assertTrue(np.allclose(boot, 1.05))
        self.assertTrue(np.allclose(seeds, [0.05, 1.05, 2.05]))


class Words(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(X.rule_1(0.03, 0.02, 0.005, 0.02, 0.001), "yes")
        self.assertEqual(X.rule_1(0.03, 0.02, 0.005, 0.02, -0.001), "not more than another run would miss")
        self.assertEqual(X.rule_1(0.019, 0.015, 0.005, 0.02, 0.01), "no")
        self.assertEqual(X.rule_1(0.03, 0.004, 0.005, 0.02, 0.01), "unresolved")
        self.assertEqual(X.rule_2(0.03, 0.01, 0.05), "contrastive")
        self.assertEqual(X.rule_2(-0.03, -0.05, -0.01), "autoencoder")
        self.assertEqual(X.rule_2(0.01, 0.005, 0.02), "about the same")
        self.assertEqual(X.rule_2(0.03, -0.01, 0.05), "unresolved")
        self.assertEqual(X.rule_3(0.7, 0.4, 0.9), "mostly the training")
        self.assertEqual(X.rule_3(0.1, 0.0, 0.3), "mostly the network")
        self.assertEqual(X.rule_3(0.7, 0.1, 0.9), "part, or unresolved")
        self.assertEqual(X.rule_3(0.35, 0.25, 0.45), "part, or unresolved")


class Scans(unittest.TestCase):
    def test_blocks(self):
        rng = RNG(4)
        image = rng.uniform(1, 2, (8, 8, 8)).astype(np.float16)
        image[:3] = 0
        vol, brain = X.standard_volume(image)
        inside = image[image != 0].astype(np.float64)
        self.assertAlmostEqual(float(vol[5, 5, 5]), (float(image[5, 5, 5]) - inside.mean()) / inside.std(), places=4)
        self.assertTrue((vol[:3] == 0).all())
        mean, detail, count = X.block_maps(vol, brain)
        self.assertEqual(count[0, 0, 0], 0)
        self.assertEqual(count[1, 0, 0], 4)  # half of this block is outside the brain
        block = vol[3:4, 0:2, 0:2].ravel()
        self.assertAlmostEqual(float(mean[1, 0, 0]), float(block.mean()), places=5)
        whole = vol[4:6, 2:4, 6:8].ravel()
        self.assertAlmostEqual(float(detail[2, 1, 3]), float(np.log(whole.var() + X.EPS_DETAIL)), places=3)

    def test_mni(self):
        # box index 95 on x is scan index 90, MNI 0; the block (47, ...) holds indices 94 and 95
        self.assertEqual(X.block_to_mni((47, 57, 38)), (-0.5, 0.5, -0.5))

    def test_correlation(self):
        rng = RNG(5)
        x, u = rng.standard_normal((40, 6)), rng.standard_normal((40, 2))
        a, b = X.Correlation(6, 2), X.Correlation(6, 2)
        a.add(x[:25], u[:25])
        b.add(x[25:], u[25:])
        want = np.corrcoef(x.T, u.T)[6:, :6]
        self.assertTrue(np.allclose(a.plus(b).r(), want))

    def test_directions(self):
        rng = RNG(6)
        n = 500
        t = rng.standard_normal(n)
        parts = {}
        for s in X.SEEDS:
            p = np.outer(t, rng.standard_normal(5)) + 0.2 * rng.standard_normal((n, 5))
            parts[s] = (p[:300], p[300:])
        scores, share, agree, pieces = X.directions(parts)
        self.assertTrue(np.allclose(sum(pieces), scores))
        self.assertGreater(abs(np.corrcoef(scores[:, 0], t)[0, 1]), 0.95)
        self.assertGreater(share[0], 0.7)
        self.assertGreater(agree[:, 0].min(), 0.9)
        self.assertLess(agree[:, 2].min(), 0.5)  # noise: at least one seed does not agree (or points the other way)


class WholeJob(unittest.TestCase):
    """The scorer from files to rules on a tiny made-up study: 90 people, scans of 32^3."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.kept = (Z.PEOPLE, Z.C1_SHA, X.RES, X.RES_BLOCK, Z.MASK_SCANS, Z.CHUNK)
        X.RES, X.RES_BLOCK, Z.MASK_SCANS, Z.CHUNK = 32, 16, 8, 7
        self.ids = {k: np.array([f"{i:03d}_S_{1000 + i}" for i in range(a, b)]) for k, a, b in (
            ("train", 0, 60), ("val", 60, 78), ("test", 78, 90))}
        rng = RNG(7)
        self.latent = rng.standard_normal((90, 3))
        for name, units in Z.UNITS.items():
            for s in X.SEEDS:
                self.write_code(name, s, units, rng)
        bank = self.root / "bank"
        bank.mkdir()
        for view in ("t1", "flair"):
            vols = rng.uniform(0.5, 1.5, (90, 32, 32, 32))
            vols[:, 8:12, 8:12, 8:12] += 0.5 * self.latent[:, :1, None, None]
            vols[:, :4] = 0
            for k, a, b in (("train", 0, 60), ("val", 60, 78), ("test", 78, 90)):
                np.save(bank / f"{k}_{view}.npy", vols[a:b].astype(np.float16))
        for k, x in self.ids.items():
            np.save(bank / f"{k}_ids.npy", x)

    def write_code(self, name, s, units, rng, ids=None):
        path = Z.path_of(self.root, name, s)
        path.parent.mkdir(parents=True, exist_ok=True)
        z = np.stack([self.latent @ rng.standard_normal((3, units)) + 0.3 * rng.standard_normal((90, units))
                      for _ in range(2)]).astype(np.float32)
        ids = ids or self.ids
        np.savez(path, ids_train=ids["train"], ids_val=ids["val"], ids_test=ids["test"], code_train=z[:, :60],
                 code_val=z[:, 60:78], code_test=z[:, 78:])

    def tearDown(self):
        Z.PEOPLE, Z.C1_SHA, X.RES, X.RES_BLOCK, Z.MASK_SCANS, Z.CHUNK = self.kept
        self.tmp.cleanup()
        for m in ("score287", "swap_tests"):
            sys.modules.pop(m, None)

    def test_whole_job(self):
        import hashlib

        Z.PEOPLE = (60, 30)
        Z.C1_SHA = {s: hashlib.sha256(Z.path_of(self.root, "C1", s).read_bytes()).hexdigest()[:12] for s in X.SEEDS}
        rng = RNG(8)
        fake = types.ModuleType("score287")
        fake.freesurfer_targets = lambda a, ids: {"rows": np.arange(90), "whole": rng.standard_normal((90, 4)),
                                                  "log_icv": rng.standard_normal(90)}
        fake.label_correlations = lambda scores, ids, a, n: {
            "columns": sorted(scores), "labels": ["age", "wmh"], "n_held": [30, 30], "n_all": [90, 90],
            "r_held": [[0.1] * len(scores), [0.9] * len(scores)], "r_all": [[0.1] * len(scores)] * 2}
        swap = types.ModuleType("swap_tests")
        swap.acquisition_table = lambda m, an, ids: {s: rng.standard_normal(3) for s in ids}
        sys.modules.update(score287=fake, swap_tests=swap)
        out = self.root / "out"
        Z.score(Namespace(out_dir=str(out), adni=str(self.root), bank=str(self.root / "bank"), processes=4, threads=3,
                          crop=16, manifest=None, anchors=None))
        text = (out / "score.json").read_text()
        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", text))
        sc = json.loads(text)
        self.assertTrue(sc["gate_I"]["passes"])
        self.assertFalse(sc["gate_R"]["passes"])  # made-up codes cannot repeat stage 207's numbers
        for arm, s in sc["split"].items():
            self.assertAlmostEqual(np.median(s["coarse"]["seeds"]), s["coarse"]["point"])
        with np.load(out / "maps.npz", allow_pickle=False) as d:
            for k in d.files:
                self.assertIn(d[k].dtype, (np.float16, np.bool_), k)
                self.assertIn(d[k].shape, ((16,) * 3, (32,) * 3), k)
            strongest = np.abs(d["C1_T1_d1_brightness"]).max()
        self.assertGreater(strongest, 0.1)
        sc["gate_R"]["passes"] = True
        (out / "score.json").write_text(json.dumps(sc))
        (out / "sim.json").write_text(json.dumps({"f": 0.001, "L": 0.02, "gate_N": True}))
        res = Z.rules(out / "score.json", out / "sim.json")
        self.assertIn(res["rule_1"], ("yes", "no", "unresolved", "not more than another run would miss"))
        self.assertIn("RULE 4", (out / "rules.txt").read_text())
        (out / "sim.json").write_text(json.dumps({"f": 0.001, "L": 0.02, "gate_N": False}))
        self.assertNotIn("rule_1", Z.rules(out / "score.json", out / "sim.json"))

    def test_other_people_are_refused(self):
        ids = {k: x.copy() for k, x in self.ids.items()}
        ids["train"][:2] = ids["train"][:2][::-1]
        self.write_code("A2", 1, 64, RNG(9), ids)
        with self.assertRaises(SystemExit):
            Z.load(self.root)


if __name__ == "__main__":
    unittest.main()
