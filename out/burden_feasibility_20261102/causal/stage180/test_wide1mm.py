"""Tests for stage 180's wide1mm.py, on stand-ins (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage180/test_wide1mm.py
"""

import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wide1mm as W  # noqa: E402

D = HERE.parents[1]
PANEL_SHA = "92e7c6423f08"  # panel_check.py on the PC and the cluster's stage90/panel_check.py, 11 Dec


def loo_kernel():
    """panel_check.LooKernel from the pinned file's own source (importing panel_check needs the training stack)."""
    src = (D / "panel_check.py").read_text()
    ns = {"np": np, "GAMMAS": W.GAMMAS, "ALPHAS": W.ALPHAS}
    exec(src[src.index("def standardized("):src.index("def inverse_root(")], ns)
    return ns["LooKernel"]


def toy(n_train=240, n_test=90, width=20, targets=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_train + n_test, width)) * rng.uniform(0.5, 3.0, width)
    y = np.column_stack([np.sin(x[:, 0]) + 0.3 * x[:, 1], x[:, 2] * x[:, 3], x[:, 4], rng.standard_normal(len(x))])
    y = y[:, :targets] + 0.5 * rng.standard_normal((len(x), targets))
    return x[:n_train], x[n_train:], y[:n_train]


class Readouts(unittest.TestCase):
    def test_the_pinned_kernel_and_grid(self):
        self.assertEqual(hashlib.sha256((D / "panel_check.py").read_bytes()).hexdigest()[:12], PANEL_SHA)
        src = (D / "pool_check.py").read_text()
        self.assertIn(f"GAMMAS = {W.GAMMAS}", src)
        self.assertIn(f"ALPHAS = {W.ALPHAS}", src)

    def test_ols_first_stage_is_stage_105s_kernel(self):
        x_tr, x_te, y = toy()
        mine = W.TwoStage(x_tr, x_te, "ols").predict(y)[0]
        loo = loo_kernel()(x_tr, x_te)
        theirs = np.column_stack([loo.predict(y[:, [j]])[0][:, 0] for j in range(y.shape[1])])
        np.testing.assert_allclose(mine, theirs, atol=1e-8)

    def test_ridge_first_stage_is_k_prime_per_target(self):
        from sklearn.linear_model import RidgeCV

        x_tr, x_te, y = toy(seed=1)
        mine = W.TwoStage(x_tr, x_te, "ridge").predict(y)[0]
        base = loo_kernel()

        class KPrime(base):
            def predict(self, yy):
                r = RidgeCV(alphas=W.A.RIDGE_ALPHAS).fit(self.design_train[:, 1:], yy[:, 0])
                resid = yy - r.predict(self.design_train[:, 1:])[:, None]
                best = None
                for g, (lam, vec, _) in self.kernels.items():
                    proj, sq = vec.T @ resid, vec**2
                    for a in self.alphas:
                        shrink = lam / (lam + a)
                        loo = (resid - vec @ (shrink[:, None] * proj)) / (1 - sq @ shrink)[:, None]
                        err = float((loo**2).sum())
                        if best is None or err < best[0]:
                            best = (err, g, a)
                _, g, a = best
                lam, vec, k_test = self.kernels[g]
                beta = vec @ ((vec.T @ resid) / (lam + a)[:, None])
                return r.predict(self.design_test[:, 1:])[:, None] + k_test @ beta, (g, a)

        ref = KPrime(x_tr, x_te)
        theirs = np.column_stack([ref.predict(y[:, [j]])[0][:, 0] for j in range(y.shape[1])])
        np.testing.assert_allclose(mine, theirs, atol=1e-6)

    def test_padding_is_shared_deterministic_and_leaves_the_code(self):
        rng = np.random.default_rng(2)
        tr1, he1 = rng.standard_normal((2, 50, 20)), rng.standard_normal((2, 30, 20))
        tr2, he2 = rng.standard_normal((2, 50, 20)), rng.standard_normal((2, 30, 20))
        a_tr, a_he = W.pad(tr1, he1, 0)
        b_tr, b_he = W.pad(tr2, he2, 0)
        c_tr, _ = W.pad(tr1, he1, 1)
        self.assertEqual((a_tr.shape, a_he.shape), ((2, 50, 64), (2, 30, 64)))
        np.testing.assert_array_equal(a_tr[..., :20], tr1)
        np.testing.assert_array_equal(a_tr[..., 20:], b_tr[..., 20:])  # one matrix per draw, every code
        np.testing.assert_array_equal(a_tr[0, :, 20:], a_tr[1, :, 20:])  # and both views
        np.testing.assert_array_equal(a_he[..., 20:], b_he[..., 20:])
        self.assertFalse(np.allclose(a_tr[..., 20:], c_tr[..., 20:]))
        np.testing.assert_array_equal(W.pad(tr1, he1, 0)[0], a_tr)
        with self.assertRaises(ValueError):
            W.pad(rng.standard_normal((2, 5, 64)), rng.standard_normal((2, 3, 64)), 0)


def stand_in(lesion_own_flair, table_gain=0.0, n=253, boot_n=200, seed=0):
    """R2 and resamples for every reading of plan(), then the draws averaged. Every code reads the table at .30
    (64-unit autoencoders + table_gain); ST128SV's own part in FLAIR reads lesion_own_flair[kind]."""
    rng = np.random.default_rng(seed)
    names = [f"M{i}" for i in range(n - 1)] + [W.LESION]
    j = n - 1
    r2, boot = {k: {} for k in W.KEYS}, {k: {} for k in W.KEYS}
    for name, lab, _, _ in W.plan():
        kind = lab.split("_s")[0]
        for key in W.KEYS:
            for view in W.VIEWS:
                if lab == "image":
                    point = np.where(np.arange(n) < W.READABLE_COUNTS[key], 0.30, 0.05)
                else:
                    point = 0.30 + (table_gain if kind.endswith("ae64") else 0.0) + 0.002 * rng.normal(size=n)
                    if key == "own" and view == "FLAIR":
                        point[j] = lesion_own_flair.get(kind, 0.10) + 0.002 * rng.normal()
                r2[key].setdefault(name, {})[view] = point
                boot[key][(name, view)] = point + 0.01 * rng.normal(size=(boot_n, n))
    r2, boot = W.averaged_draws(r2, boot)
    v3 = {key: {v3n: {view: float(r2[key][W.reading(lab, "K")][view][j]) for view in W.VIEWS}
                for lab, v3n in W.V3_NAMES.items()} for key in W.KEYS}
    return r2, boot, names, v3


def training(d, stopped="patience", units=64):
    for s in W.SEEDS:
        (Path(d) / f"training_ae192_u64_s{s}.json").write_text(json.dumps(
            {"units": units, "edge": 192, "views": {"t1": {"stopped": "patience"}, "flair": {"stopped": stopped}}}))


def read(lesion, table_gain=0.0, stopped="patience", units=64, spoil_replica=False):
    r2, boot, names, v3 = stand_in(lesion, table_gain)
    if spoil_replica:
        v3["own"]["ae192u20_s1"]["FLAIR"] += 0.01
    rep = W.report_from(r2, boot, names, v3)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "score.json").write_text(json.dumps(rep))
        training(tmp, stopped, units)
        v = W.rules(Path(tmp) / "score.json", tmp, Path(tmp) / "rules.txt")
        text = (Path(tmp) / "rules.txt").read_text()
    return v, rep, text


LOW = {"1mm_c20": 0.25, "1mm_ae20": 0.02}


class Rules(unittest.TestCase):
    def test_plan_covers_every_reading_once(self):
        produced = [name for name, _, _, _ in W.plan()]
        self.assertEqual(len(produced), len(set(produced)))
        self.assertEqual(len(produced), 59)
        averaged = {n.rsplit("|pad", 1)[0] + "|pad" for n in produced if "|pad" in n}
        for s in W.sets().values():
            for g in s.values():
                for x in g:
                    self.assertIn(x, set(produced) | averaged)
        self.assertNotIn("1mm_c20_s42", {lab for _, lab, _, _ in W.plan()})  # stage 157's confirmation stays blind

    def test_lead_holds_when_width_does_not_help(self):
        v, rep, text = read({**LOW, "1mm_ae64": 0.03})
        self.assertEqual((v["C"], v["replica"], v["readable"]), (True, True, True))
        self.assertEqual(v["L"], "holds")
        self.assertEqual((v["W1_whole"], v["W1_own"]), ("no gain", "no gain"))
        self.assertTrue(text.startswith("== Stage 180"))
        self.assertLess(rep["gates"]["replica"]["max_abs"], 1e-12)

    def test_partly_closes_and_reverses(self):
        self.assertEqual(read({**LOW, "1mm_ae64": 0.19})[0]["L"], "partly")
        self.assertEqual(read({**LOW, "1mm_ae64": 0.25})[0]["L"], "closes")
        self.assertEqual(read({**LOW, "1mm_ae64": 0.32})[0]["L"], "reverses")

    def test_share_closed_and_the_table(self):
        v, rep, _ = read({**LOW, "1mm_ae64": 0.135}, table_gain=0.06)
        fl = rep["blocks"]["1mm_Kprime_64cols"]["own"]["lesion"]["FLAIR"]
        self.assertAlmostEqual(fl["share_closed"]["point"], 0.5, delta=0.03)
        self.assertEqual((v["W1_whole"], v["W1_own"]), ("helps", "helps"))
        self.assertEqual(W.verdict_m(rep["blocks"]["1mm_Kprime_64cols"]["whole"]["D"]["a64-c20"]), "better")

    def test_gates(self):
        self.assertEqual(read({**LOW, "1mm_ae64": 0.03}, stopped="cap")[0]["L"], "not read")
        self.assertEqual(read({**LOW, "1mm_ae64": 0.03}, units=20)[0]["W1_own"], "not read")
        v = read({**LOW, "1mm_ae64": 0.03}, spoil_replica=True)[0]
        self.assertEqual((v["replica"], v["L"]), (False, "not read"))

    def test_nothing_shaped_like_a_subject_id(self):
        _, rep, _ = read({**LOW, "1mm_ae64": 0.03})
        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", json.dumps(rep)))


if __name__ == "__main__":
    unittest.main()
