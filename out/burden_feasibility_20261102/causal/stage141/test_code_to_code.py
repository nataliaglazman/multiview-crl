"""Tests for stage 141's code_to_code.py, on stand-in codes (no ADNI data, no bundles). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage141/test_code_to_code.py
"""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned adni_anchors.py comes first
import code_to_code as T  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
SMALL = (  # four seeds per width keep the tests quick; the rules use stage 123's seeds
    ("10", "ae10", "AE10", "p10", "P10", (1, 2, 3, 4)),
    ("16", "ae16", "AE16", "c16", "C16", (5, 6, 7, 8)),
)


def stand_in_synthetic(n=240, seed=0, ae_has_burden=False):
    """Seven independent factors (their own parts are themselves). Each contrastive code holds all seven, each
    autoencoder all but burden (unless ae_has_burden) and two style columns, each seed with its own rotation and noise."""
    rng = np.random.default_rng(seed)
    own = rng.normal(size=(n, 7))
    style = rng.normal(size=(n, 2))
    loaded = {}
    for w, ae_label, _, c_label, _, seeds in SMALL:
        codes = {}
        for s in seeds:
            for label, parts in ((c_label, [own]), (ae_label, [own if ae_has_burden else np.delete(own, 2, 1), style])):
                x = np.column_stack(parts)
                rot = np.linalg.qr(rng.normal(size=(x.shape[1], x.shape[1])))[0]
                codes[f"{label}_s{s}"] = {v: np.tanh(0.5 * x @ rot) + 0.05 * rng.normal(size=x.shape)
                                          for v in T.VIEWS}
        loaded[w] = (codes, NAMES, own, {"n_rows": n})
    return loaded


class Pooled(unittest.TestCase):
    def test_pooled_and_its_resamples(self):
        rng = np.random.default_rng(0)
        y = rng.normal(size=(50, 3))
        p = y + 0.5 * rng.normal(size=y.shape)
        ones = np.ones((1, 50))
        self.assertAlmostEqual(T.boot_pooled(y, p, ones)[0], T.pooled(y, p))
        expected = 1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
        self.assertAlmostEqual(T.pooled(y, p), expected)
        counts = T.counts_of(50, boot_n=20)
        self.assertEqual(counts.shape, (20, 50))
        self.assertTrue((counts.sum(1) == 50).all())
        idx = np.repeat(np.arange(50), counts[3].astype(int))  # one resample, written out
        self.assertAlmostEqual(T.boot_pooled(y, p, counts[3:4])[0], T.pooled(y[idx], p[idx]))

    def test_augment_is_stage_135s(self):
        spec = importlib.util.spec_from_file_location("lesion_share", HERE.parent / "stage135" / "lesion_share.py")
        ls = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ls)
        rng = np.random.default_rng(1)
        x, extra = rng.normal(size=(40, 5)), rng.normal(size=(40, 2))
        np.testing.assert_array_equal(T.augment(x, extra), ls.augment(x, extra))


class CrossFit(unittest.TestCase):
    def test_a_function_of_x_is_predicted_and_noise_is_not(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(300, 4))
        folds = T.fold_list(300)
        self.assertEqual(sorted(np.concatenate(folds).tolist()), list(range(300)))
        y = np.column_stack([np.sin(x[:, 0]) + x[:, 1] ** 2, x[:, 2] * x[:, 3]]) + 0.05 * rng.normal(size=(300, 2))
        self.assertGreater(T.cross_fit(x, y, folds)["kernel"], 0.8)
        self.assertLess(T.cross_fit(rng.normal(size=(300, 4)), y, folds)["kernel"], 0.05)


class Synthetic(unittest.TestCase):
    def test_tasks(self):
        tasks = T.tasks_of(T.WIDTHS[2])  # 16 units, five seeds
        self.assertEqual(len(tasks), 5 * (2 * T.PARTNERS + 4 * T.PREDICTORS))
        first = [t for t in tasks if t[1] == 76]
        self.assertIn(("C", 76, "partner", "c16_s76", "c16_s77", None), first)
        self.assertIn(("C", 76, "other+own", "c16_s76", "ae16_s76", "own"), first)
        self.assertNotIn(("C", 76, "partner", "c16_s76", "c16_s76", None), first)  # never its own partner
        self.assertIn(("A", 80, "partner", "ae16_s80", "ae16_s76", None), tasks)  # cyclic

    def test_the_known_gap_is_seen_and_closed_by_the_own_parts(self):
        with mock.patch.object(T, "WIDTHS", SMALL):
            report = T.synthetic_run(stand_in_synthetic(), jobs=4)
            c = report["widths"]["10"]["C"]
            self.assertGreater(c["median_gap"], 0.05)
            self.assertTrue(c["all_above_zero"])
            self.assertGreater(c["closed_other+own"], 0.5)
            self.assertGreater(report["widths"]["16"]["A"]["median_gap"], 0.05)  # style: the reverse gap
            self.assertEqual(T.verdict_p(report), "sees it")
            json.dumps(report)
            level = T.synthetic_run(stand_in_synthetic(seed=3, ae_has_burden=True), jobs=4)
            self.assertLess(level["widths"]["10"]["C"]["median_gap"], 0.02)
            self.assertEqual(T.verdict_p(level), "blind")

    def test_verdicts(self):
        def rep(g10, g16, close=0.8, above=True):
            block = lambda g: {"C": {"median_gap": g, "all_above_zero": above, "closed_other+own": close}}  # noqa
            return {"widths": {"10": block(g10), "16": block(g16)}}

        self.assertEqual(T.verdict_p(rep(0.08, 0.06)), "sees it")
        self.assertEqual(T.verdict_p(rep(0.08, 0.06, close=0.4)), "partly")
        self.assertEqual(T.verdict_p(rep(0.08, 0.06, above=False)), "partly")
        self.assertEqual(T.verdict_p(rep(0.08, 0.03)), "partly")
        self.assertEqual(T.verdict_p(rep(0.01, 0.015)), "blind")


def stand_in_adni(n_train=260, n_held=120, ae_misses=True, seed=0):
    """Eight shared factors: the three 20-unit seeds hold them all (each its own rotation, plus noise units), the
    autoencoders all but one (unless not ae_misses) and two scan-style columns."""
    rng = np.random.default_rng(seed)
    n = n_train + n_held
    f = rng.normal(size=(n, 8))
    style = rng.normal(size=(n, 2))
    reps = {}

    def put(label, kind, x, parent=None):
        views = np.stack([np.tanh(0.5 * x) + 0.05 * rng.normal(size=x.shape) for _ in T.VIEWS])
        reps[label] = (kind, x.shape[1], parent, views[:, :n_train], views[:, n_train:])

    for t in T.TARGETS:
        x = np.column_stack([f, 0.3 * rng.normal(size=(n, 12))])
        put(t, "code", x @ np.linalg.qr(rng.normal(size=(20, 20)))[0])
    for ae in T.AES:
        held = np.delete(f, 0, 1) if ae_misses else f
        x = np.column_stack([held, style])
        x = np.column_stack([x, 0.3 * rng.normal(size=(n, 14 - x.shape[1]))])
        put(ae, "code", x)
        put(ae + T.A.UNTRAINED, "floor", rng.normal(size=(n, 14)), ae)
    put("adni_codebatch_predict1_c20_20k_s42_u14", "chart", f @ rng.normal(size=(8, 14)) + 0.1 * rng.normal(size=(n, 14)),
        T.TARGETS[0])
    put("image", "image", np.column_stack([f, style, rng.normal(size=(n, 20))]))
    return reps


class Adni(unittest.TestCase):
    def test_an_autoencoder_missing_a_shared_factor_misses_content(self):
        report = T.adni_run(stand_in_adni(), boot_n=60)
        for ae in T.AES:
            self.assertGreater(report["M"][ae]["G"]["point"], 0.05)
        self.assertEqual(T.verdict_m(report), "misses some")
        self.assertIn("image", report["described"]["other_predictors"])
        self.assertIn("adni_codebatch_predict1_c20_20k_s42_u14", report["described"]["other_targets"])
        u14 = report["described"]["other_targets"]["adni_codebatch_predict1_c20_20k_s42_u14"]["ae64"]
        self.assertEqual(len(u14["targets"]), 1)
        self.assertNotRegex(json.dumps(report), r"\d{3}_S_\d{4}")

    def test_an_autoencoder_holding_every_factor_holds_it_all(self):
        report = T.adni_run(stand_in_adni(ae_misses=False, seed=1), boot_n=60)
        self.assertEqual(T.verdict_m(report), "holds it all")

    def test_the_rules_read_m_only_when_p_sees(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            adni_path, syn_path = Path(tmp) / "adni.json", Path(tmp) / "syn.json"
            adni_path.write_text(json.dumps(T.adni_run(stand_in_adni(), boot_n=40)))
            for verdict_p, expected in (("sees it", "misses some"), ("blind", "not read (P is blind)")):
                with mock.patch.object(T, "verdict_p", lambda r, v=verdict_p: v):
                    syn_path.write_text(json.dumps({"widths": {}}))
                    out = T.rules(syn_path, adni_path, Path(tmp) / "rules.txt")
                    self.assertEqual(out["M"], expected)
                    self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("== Stage 141"))


if __name__ == "__main__":
    unittest.main()
