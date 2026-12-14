"""Tests for stage 184's seed_stability.py (stand-in codes only). Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102/causal/stage184:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
python -m unittest test_seed_stability"""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

import seed_stability as S

STAGE181 = Path(S.__file__).resolve().parent.parent / "stage181"


def stage181_predict_k():
    """stage 181's recross.predict_k, imported with its pinned modules first on the path."""
    sys.path.insert(0, str(STAGE181))
    try:
        for name in ("adni_anchors", "code_to_code", "recross"):
            sys.modules.pop(name, None)
        recross = importlib.import_module("recross")
        return recross.predict_k
    finally:
        sys.path.remove(str(STAGE181))


class Readout(unittest.TestCase):
    def test_kprime_equals_stage181(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((260, 6))
        y = np.column_stack([np.sin(x[:, 0]) + 0.1 * rng.standard_normal(260), x[:, 1] * x[:, 2],
                             rng.standard_normal(260)])
        fit, held = np.arange(200), np.arange(200, 260)
        ys_fit, _ = S.standardize(y[fit], y[held])
        ours = S.predict(x[fit], x[held], ys_fit)
        theirs = stage181_predict_k()(x[fit], x[held], ys_fit)
        for ro in S.READOUTS:
            np.testing.assert_allclose(ours[ro], theirs[ro], atol=1e-6)

    def test_function_is_read_noise_is_not(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((400, 4))
        y = np.column_stack([np.tanh(x[:, 0]) + x[:, 1] ** 2, x[:, 2] - x[:, 3]])
        ys, p = S.cross_fit(x, [y, rng.standard_normal((400, 2))], S.fold_list(400))[0]
        self.assertGreater(S.scores(ys, p["kernel"])["a"], 0.9)
        ys, p = S.cross_fit(x, [y, rng.standard_normal((400, 2))], S.fold_list(400))[1]
        self.assertLess(S.scores(ys, p["kernel"])["a"], 0.05)


class Statistics(unittest.TestCase):
    def test_a_is_mean_whitened_r2_and_ignores_unit_mixing(self):
        rng = np.random.default_rng(2)
        y = rng.standard_normal((500, 3)) * [3.0, 1.0, 0.2]
        p = y * [0.9, 0.5, 0.0] + 0.01 * rng.standard_normal((500, 3))
        s = S.scores(y, p)
        # per direction R2 about .99, .75 and 0: a is their mean, P is dominated by the large direction
        self.assertAlmostEqual(s["a"], np.mean([1 - 0.1**2, 1 - 0.5**2, 0.0]), delta=0.03)
        self.assertGreater(s["P"], 0.9)
        self.assertLess(s["last"], 0.05)
        mix = rng.standard_normal((3, 3))
        self.assertAlmostEqual(S.scores(y @ mix, p @ mix)["a"], s["a"], places=6)

    def test_boot_a_without_resampling_is_the_point(self):
        rng = np.random.default_rng(3)
        y = rng.standard_normal((300, 4))
        p = 0.7 * y + 0.3 * rng.standard_normal((300, 4))
        ones = np.ones((2, 300))
        np.testing.assert_allclose(S.boot_a(y, p, ones), S.scores(y, p)["a"], atol=1e-6)

    def test_group_pairs_and_compare(self):
        rng = np.random.default_rng(4)
        n = 300
        stable = S.sim_group(rng, n, 3, 6, own=0, curve=0.0, noise=0.05)
        loose = S.sim_group(rng, n, 3, 6, own=3, curve=0.0, noise=0.05)
        folds, counts = S.fold_list(n), S.counts_of(n, boot=50)
        pc, bc = S.group_pairs(stable, list(stable), folds, counts, S.RIDGE_ONLY)
        pa, ba = S.group_pairs(loose, list(loose), folds, counts, S.RIDGE_ONLY)
        self.assertEqual(len(pc), 6)
        self.assertNotIn(("s0", "s0"), pc)
        d = S.compare(pc, bc, pa, ba, "linear")
        # half of the loose arm's directions are its own: a about .5 against about 1
        self.assertGreater(d["point"], 0.35)
        self.assertGreater(d["lo"], 0.2)

    def test_reduce_keeps_top_components(self):
        rng = np.random.default_rng(5)
        code = rng.standard_normal((2, 200, 8)) * np.linspace(3, 0.1, 8)
        r = S.reduce(code, np.arange(150), 3)
        self.assertEqual(r.shape, (2, 200, 3))
        self.assertGreater(r[0, :150].var(0)[0], r[0, :150].var(0)[2])


def fake_sim(path, d_adni=(0.01, -0.02, 0.005), d_syn=(0.002, -0.004)):
    def rep(d):
        arm = {"linear": {"a": {"median": 0.9, "min": 0.9, "max": 0.9}, "P": {"median": 0.9, "min": 0.9, "max": 0.9},
                          "last": {"median": 0.8, "min": 0.8, "max": 0.8}}}
        return {"D": {"point": d, "lo": d - 0.01, "hi": d + 0.01}, "C": arm, "A": arm}

    sim = {"cells": {"adni_null_low_linear": {"reps": [rep(d) for d in d_adni]},
                     "synthetic_null_u10_linear": {"reps": [rep(d) for d in d_syn]}}}
    Path(path).write_text(__import__("json").dumps(sim))


def write_export(path, code, ids, n_train, n_val):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, code_train=code[:, :n_train], code_val=code[:, n_train:n_train + n_val],
             code_test=code[:, n_train + n_val:], ids_train=ids[:n_train], ids_val=ids[n_train:n_train + n_val],
             ids_test=ids[n_train + n_val:])


class Parts(unittest.TestCase):
    def test_adni_end_to_end_on_stand_ins(self):
        import json
        import re
        import tempfile

        rng = np.random.default_rng(6)
        n, n_train, n_val = 220, 150, 35
        ids = np.array([f"{100 + i % 900:03d}_S_{1000 + i}" for i in range(n)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = {}
            # autoencoders: every seed a map of one content; contrastive: a quarter of each seed's directions its own
            for name, own, units in (("ae20mm2", 0, 20), ("c20mm2", 5, 20), ("ae64mm2", 0, 64), ("c64mm2", 0, 64),
                                     ("c20mm3", 5, 20), ("ae14mm3", 0, 14), ("c20mm1", 5, 20), ("ae20mm1", 0, 20)):
                groups[name] = S.sim_group(rng, n, 3, units, own=own, curve=0.0, noise=0.05)
            for group, paths in S.adni_paths(root).items():
                for k, (seed, path) in enumerate(paths.items()):
                    write_export(path, groups[group][f"s{k}"], ids, n_train, n_val)
            out = root / "adni.json"
            S.adni(out, root)
            text = out.read_text()
            self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", text))
            rep = json.loads(text)
            self.assertEqual(rep["subjects"], n)
            self.assertEqual(rep["cells"]["2mm_20"]["pairs"], {"C": 6, "A": 6})
            self.assertEqual(rep["cells"]["1mm_20"]["pairs"], {"C": 2, "A": 6})
            self.assertLess(rep["cells"]["2mm_20"]["D"]["point"], -0.1)  # the stand-in autoencoder is more stable
            self.assertNotIn("c20mm1_s42", json.dumps(rep["pairs"]))
            syn = self._synthetic(root)
            sim = root / "sim.json"
            fake_sim(sim)
            v = S.rules(sim, syn, out, root / "rules.txt")
            self.assertEqual(v["S_adni_2mm_20"], "autoencoder more stable")
            self.assertIn("S_synthetic_8", v)

    def _synthetic(self, root):
        """A one-width synthetic report on stand-in bundles: seeds 6-8, 200 subjects."""
        import json

        rng = np.random.default_rng(7)
        n = 200
        z = rng.standard_normal((n, 7))
        own = z + 0.1 * rng.standard_normal((n, 7))
        meta = json.dumps({"content_factor_names": ["brain", "ventricle", "burden", "thickness", "temporal", "lr",
                                                    "sulcal"], "factor_digest": "x", "step": 20000, "untrained": False})
        saved = dict(S.SYN_WIDTHS)
        try:
            S.SYN_WIDTHS.clear()
            S.SYN_WIDTHS["8"] = ("fake_ae_c8", "fake_c_c8", (6, 7, 8))
            for prefix, noise in (("fake_ae_c8", 0.05), ("fake_c_c8", 0.05)):
                for s in (6, 7, 8):
                    code = [np.tanh(z @ rng.standard_normal((7, 8))) + noise * rng.standard_normal((n, 8))
                            for _ in range(2)]
                    np.savez(root / f"{prefix}_s{s}.npz", emb_view1=code[0], emb_view2=code[1], z_content=z,
                             z_own=own, meta=meta)
            out = root / "synthetic.json"
            S.synthetic(out, root)
        finally:
            S.SYN_WIDTHS.clear()
            S.SYN_WIDTHS.update(saved)
        rep = json.loads(out.read_text())
        blk = rep["widths"]["8"]
        self.assertEqual(blk["cell"]["pairs"], {"C": 6, "A": 6})
        self.assertEqual(set(blk["own"]["C"]["factors"]), {"brain", "ventricle", "burden", "thickness", "temporal",
                                                           "lr", "sulcal"})
        # the stand-in codes are functions of the factors: the truth reads them well, and style (unrelated rows) not
        self.assertGreater(blk["truth"]["C_s6"]["content"]["T1"]["kernel"], 0.5)
        self.assertLess(blk["truth"]["C_s6"]["style"]["T1"]["kernel"], 0.1)
        return out



class Spectra(unittest.TestCase):
    def test_spectra_count_directions(self):
        import code_spectra as C

        rng = np.random.default_rng(8)
        x = rng.standard_normal((5000, 4)) * np.array([10, 3, 0.5, 0.05])
        raw = C.describe(C.shares(x, corr=False))
        self.assertEqual((raw["n95"], raw["n99"]), (2, 2))
        self.assertLess(raw["min"], 1e-4)
        cor = C.describe(C.shares(x, corr=True))
        self.assertEqual(cor["n95"], 4)
        self.assertGreater(cor["pr"], 3.9)

if __name__ == "__main__":
    unittest.main()
