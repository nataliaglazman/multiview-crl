"""Stage 255's tests (rules in causal/stage255/NOTES.md): fast checks of core255 and score255, and check P.

  cd out/burden_feasibility_20261102/causal/stage255
  PYTHONPATH=.:../stage240:../stage187:../..:../../../regional_pilot_20261028/shim:../../../.. python -m unittest -q test_score255
  ... python test_score255.py --pilot [--draws N] [--workers N] [--set rho_z=.. rho_h=.. view_noise=..]   # calibration
  ... python test_score255.py --check-p [--workers N]                                                     # check P

Check P (NOTES, "Check P"): a simulated world at ADNI's n (710 training and 272 held-out readout subjects, six label
families, 30 measures, three 20-unit seeds in two views). P1: each seed's code carries its own share of a scanner
vector (a sum of per-class effects of every label, small sites included) and the targets carry the same vector's
shifts. P2: the same with an anatomy vector that the labels do not touch. --pilot reads A_none alone (never an
adjusted arm) on draws 100 on, to set the world's levels to C's (M(W) about .19, Delta_J about .03, whole table).
"""

import argparse
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import code_to_code as T
import core240 as C
import core255 as K
import memorisation as MEM
import recross as RC
import score255 as S

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
SEEDS = K.SEEDS


# --- small synthetic data ------------------------------------------------------------------------------------------


def small_world(n_tr=90, n_he=40, d=6, p=12, seed=0, groups=("C",), latents=8):
    """Codes (label -> (training (2, n, d), new (2, m, d))), adni_anchors-style reps with an image, measures."""
    rng = np.random.default_rng(seed)
    n = n_tr + n_he
    z = rng.standard_normal((n, latents))
    codes, reps = {}, {}
    for g in groups:
        for s in SEEDS:
            m = rng.standard_normal((latents, d))
            x = np.stack([z @ m + 0.5 * rng.standard_normal((n, d)) for _ in range(2)])
            codes[f"{g}_s{s}"] = (x[:, :n_tr].copy(), x[:, n_tr:].copy())
            reps[f"{g}_s{s}"] = ("code", d, None, *codes[f"{g}_s{s}"])
    img = np.stack([z @ rng.standard_normal((latents, 16)) + 0.3 * rng.standard_normal((n, 16)) for _ in range(2)])
    reps["image"] = ("image", 16, None, img[:, :n_tr], img[:, n_tr:])
    y = z @ rng.standard_normal((latents, p)) + 0.7 * rng.standard_normal((n, p))
    return codes, reps, y[:n_tr], y[n_tr:]


def add_parts(reps, codes, n_train, groups=("C",)):
    parts_of = {}
    for g in groups:
        parts, _ = C.split({s: codes[f"{g}_s{s}"] for s in SEEDS}, MEM.fold_labels(n_train))
        parts_of[g] = parts
        reps.update(C.derived(parts, prefix=f"{g}_"))
    return parts_of


def fake_info(n, rng, sites=3):
    """Labels for subjects S0000...: site, protocols, ADNI4, phase, field strength and an empty diagnosis."""
    fam = [f"t1fam{i}" for i in range(4)]
    out = {}
    for i in range(n):
        out[f"S{i:04d}"] = {"site": f"{i % sites:03d}", "t1_protocol": fam[rng.integers(0, 4)],
                            "flair_protocol": fam[rng.integers(0, 3)], "adni4_protocol": ("ADNI4", "earlier")[i % 2],
                            "phase": ("ADNI3", "ADNIGO")[rng.integers(0, 2)], "field_strength": "3.0",
                            "diagnosis": None, "visit": "same"}
    return out


class TestReadout(unittest.TestCase):
    def test_cross_kernel_is_cross_predict(self):
        rng = np.random.default_rng(1)
        x, y = rng.standard_normal((130, 6)), rng.standard_normal((130, 4))
        folds = T.fold_list(130)
        _, pred = K.cross_kernel(x, lambda f, h: (y[f], y[h]), folds)
        ref = RC.cross_predict(x, y, folds, standardize_y=False)[1]["kernel"]
        np.testing.assert_array_equal(pred, ref)

    def test_none_arm_is_core240_anatomy(self):
        codes, reps, x_tr, x_he = small_world()
        add_parts(reps, codes, 90)
        groups, contrasts = S.plan(("C",))
        sub = {lab: reps[lab] for labs in groups.values() for lab in labs} | {"image": reps["image"]}
        rows_tr, rows_he = np.arange(90), np.arange(40)
        mine, masks, _ = K.none_arm(sub, rows_tr, rows_he, x_tr, x_he, groups, contrasts)
        ref = C.anatomy(sub, rows_tr, rows_he, x_tr, x_he, groups, contrasts, log=lambda s: None)
        for t, _ in K.TABLES:
            self.assertGreater(ref[t]["readable"], 0, t)
            self.assertEqual(mine[t]["readable"], ref[t]["readable"])
            self.assertEqual(int(masks[t].sum()), ref[t]["readable"])
            for kind in ("M", "delta"):
                for name, sets in ref[t][kind].items():
                    for key in K.SETS:
                        self.assertEqual(mine[t][kind][name][key], sets[key], (t, kind, name, key))

    def test_arms_are_separate_fits(self):
        """A_fold and A_tgt share one K' fit per fold: equal to their own fits up to round-off; A_both exactly its own."""
        codes, reps, x_tr, x_he = small_world(d=4)
        rng = np.random.default_rng(3)
        acq = np.eye(4)[rng.integers(0, 4, 130)]
        x_meas = np.vstack([x_tr, x_he])
        ys, pred = K.arm_predictions(reps, ["C_s42"], np.arange(90), np.arange(40), x_meas, acq)
        x = K.readout_rows(reps["C_s42"], 0, np.arange(90), np.arange(40))
        folds = T.fold_list(130)
        y_f, p_f = K.cross_kernel(x, lambda f, h: K.fold_tables(x_meas, f, h), folds)
        y_t, p_t = K.cross_kernel(x, lambda f, h: K.fold_tables(x_meas, f, h, K.remover(acq, f)), folds)
        y_b, p_b = K.cross_kernel(x, lambda f, h: K.fold_tables(x_meas, f, h, K.remover(acq, f)), folds,
                                  remove_of=lambda f: K.remover(acq, f))
        np.testing.assert_array_equal(ys["A_fold"], y_f)
        np.testing.assert_array_equal(ys["A_tgt"], y_t)
        np.testing.assert_allclose(pred["A_fold"][("C_s42", 0)], p_f, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(pred["A_tgt"][("C_s42", 0)], p_t, rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(pred["A_both"][("C_s42", 0)], p_b)

    def test_fold_tables_whole_is_standardized_fit(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((50, 6)) * 3 + 1
        fit, held = np.arange(40), np.arange(40, 50)
        y_fit, y_held = K.fold_tables(x, fit, held)
        np.testing.assert_allclose(y_fit[:, :6], (x[fit] - x[fit].mean(0)) / (x[fit].std(0) + 1e-12))
        self.assertEqual(y_fit.shape, (40, 12))
        self.assertEqual(y_held.shape, (10, 12))


class TestRemover(unittest.TestCase):
    def test_orthogonal_without_penalty(self):
        rng = np.random.default_rng(5)
        a, z = rng.standard_normal((60, 4)), rng.standard_normal((60, 3))
        fit = np.arange(45)
        r = K.remover(a, fit, penalty=0.0)(z)
        ac = a[fit] - a[fit].mean(0)
        np.testing.assert_allclose(ac.T @ r[fit], 0, atol=1e-10)
        np.testing.assert_allclose(r[fit].mean(0), 0, atol=1e-12)

    def test_held_rows_change_nothing_fitted(self):
        rng = np.random.default_rng(6)
        a, z = rng.standard_normal((60, 4)), rng.standard_normal((60, 3))
        fit, held = np.arange(45), np.arange(45, 60)
        r1 = K.remover(a, fit)(z)
        z2 = z.copy()
        z2[held] += rng.standard_normal((15, 3)) * 5
        r2 = K.remover(a, fit)(z2)
        np.testing.assert_array_equal(r1[fit], r2[fit])
        np.testing.assert_allclose(r2[held] - r1[held], z2[held] - z[held], atol=1e-12)

    def test_class_effects_removed(self):
        rng = np.random.default_rng(7)
        onehot = np.eye(5)[np.repeat(np.arange(5), 30)]
        effect = onehot @ rng.standard_normal((5, 2)) * 3
        r = K.remover(onehot, np.arange(150))(effect)
        self.assertLess(np.abs(r).max(), 0.01 * np.abs(effect - effect.mean(0)).max())


class TestDesignAndRules(unittest.TestCase):
    def test_acquisition_design(self):
        sites = ["001"] * 20 + ["002"] * 16 + ["003"] * 10 + ["004"] * 14
        fams = [f"f{i % 8}" for i in range(60)]
        info = {f"S{i:04d}": {"site": sites[i], "t1_protocol": fams[i], "flair_protocol": "fl",
                              "adni4_protocol": ("ADNI4", "earlier")[i % 2], "phase": None if i < 5 else "ADNI3",
                              "field_strength": "3.0", "diagnosis": None} for i in range(60)}
        x, classes, pooled = K.acquisition_design(info, list(info))
        self.assertEqual(classes, {"site": 2, "t1_protocol": 6, "flair_protocol": 1, "adni4_protocol": 2,
                                   "phase": 1, "field_strength": 1})
        self.assertEqual(x.shape, (60, sum(c + 1 for c in classes.values())))
        self.assertAlmostEqual(pooled["site"], 24 / 60)
        self.assertAlmostEqual(pooled["phase"], 5 / 60)
        np.testing.assert_allclose(x.sum(1), 6)

    def stats(self, mw, dj, spread=0.002, seed=0):
        rng = np.random.default_rng(seed)
        p = 30
        pw, pj = np.full(p, mw), np.full(p, mw + dj)
        sw = mw + spread * rng.standard_normal((1000, 1)) + 0 * pw
        sj = sw + dj + spread * rng.standard_normal((1000, 1))
        per = {"C": {"heldout": (pw, sw)}, "C_J": {"heldout": (pj, sj)}}
        mask = np.ones(p, bool)
        st = {"M": {"C": {"heldout": C.summary(mw, sw.mean(1))}},
              "delta": {"J": {"heldout": C.summary(dj, (sj - sw).mean(1))}}}
        return st, per, mask

    def test_rule_s_forms(self):
        st, per, mask = self.stats(0.17, 0.02)
        r = K.rule_s(st, per, mask, "whole", 0.17)
        self.assertEqual((r["form"], r["verdict"]), ("fixed", "stands"))
        st, per, mask = self.stats(0.17, 0.012)
        self.assertEqual(K.rule_s(st, per, mask, "whole", 0.17)["verdict"], "not shown")
        st, per, mask = self.stats(0.17, 0.02, spread=0.02)
        self.assertEqual(K.rule_s(st, per, mask, "whole", 0.17)["verdict"], "unresolved")
        st, per, mask = self.stats(0.12, 0.013)  # below N0R's range: ratio .108 against .094
        r = K.rule_s(st, per, mask, "whole", 0.12)
        self.assertEqual((r["form"], r["verdict"]), ("ratio", "stands"))
        self.assertAlmostEqual(r["value"]["point"], 0.013 / 0.12)
        st, per, mask = self.stats(0.12, 0.010)  # ratio .083
        self.assertEqual(K.rule_s(st, per, mask, "whole", 0.12)["verdict"], "not shown")
        st, per, mask = self.stats(0.21, 0.025)  # above the range: ratio .119
        self.assertEqual(K.rule_s(st, per, mask, "whole", 0.21)["form"], "ratio")
        st, per, mask = self.stats(0.17, 0.02)
        r = K.rule_s(st, per, mask, "own", 0.09)
        self.assertEqual(r["verdict"], "unresolved")
        self.assertIn("removes too much", K.reading_s(r["verdict"], r["why"]))
        self.assertIn("uncalibrated", K.reading_s("stands"))

    def test_carries(self):
        def cell(acc, null):
            return {"balanced_accuracy": acc, "null95": null}
        audit = {str(s): {v: {lab: cell(0.1, 0.05 if (lab == "site" and v == "T1" and s != 2) else 0.2)
                              for lab in K.RULE_A_LABELS} for v in K.VIEWS} for s in SEEDS}
        c = K.carries(audit)
        self.assertEqual(c, {"site": ["T1"], "t1_protocol": [], "adni4_protocol": []})
        self.assertEqual(K.reading_a(c), "O carries site (T1)")
        self.assertEqual(K.reading_a({k: [] for k in c}), "O carries none of the three labels")


class TestConstants(unittest.TestCase):
    def test_stage249_margins(self):
        r = json.loads((CAUSAL / "stage249/sim/rules.json").read_text())
        for t in K.MARGINS:
            self.assertEqual(K.MARGINS[t], r["tables"][t]["m_J'"])
        rows = json.loads((CAUSAL / "stage249/sim/n0r.json").read_text())
        rows = rows["draws"] if isinstance(rows, dict) and "draws" in rows else rows
        rows = rows if isinstance(rows, list) else list(rows.values())
        self.assertEqual(len(rows), 200)
        self.assertEqual({json.dumps(x["setting"], sort_keys=True) for x in rows},
                         {json.dumps({"fp": 0.18, "gamma": 0.75, "kappa": 1.0, "noise": 0.05}, sort_keys=True)})
        for t in K.MARGINS:
            m = np.array([x["anatomy"][t]["M"]["W"]["heldout"]["point"] for x in rows])
            dj = np.array([x["anatomy"][t]["delta"]["J"]["heldout"]["point"] for x in rows])
            self.assertEqual(K.N0R_RANGE[t], (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))))
            self.assertEqual(K.RATIO_MARGINS[t], float(np.percentile(dj / m, 95)))

    def test_stage240_reference(self):
        a = json.loads((CAUSAL / "stage240/run/score.json").read_text())["anatomy"]
        for t, ref in S.REF_240.items():
            self.assertEqual(a[t]["readable"], S.READABLE_240[t])
            for kind, vals in ref.items():
                for k, v in vals.items():
                    self.assertEqual(a[t][kind][k][K.RULE_SET]["point"], v, (t, kind, k))


class TestEndToEnd(unittest.TestCase):
    def test_analyse_and_rules(self):
        groups = ("C", "CV")
        n_tr, n_he = 150, 60
        codes, reps, x_tr, x_he = small_world(n_tr=n_tr, n_he=n_he, groups=groups, seed=11)
        rng = np.random.default_rng(12)
        info = fake_info(n_tr + n_he, rng)
        ids = (np.array([f"S{i:04d}" for i in range(n_tr)]), np.array([f"S{i:04d}" for i in range(n_tr, n_tr + n_he)]))
        del info["S0003"]  # one unlabelled readout subject: G2 passes, the labelled reference is computed
        audit_tasks = K.audit_tasks
        K.audit_tasks = lambda *a, **k: audit_tasks(*a, **(k | {"shuffles": 5}))
        try:
            res = S.analyse(codes, n_tr, reps, ids, np.arange(n_tr), np.arange(n_he), x_tr, x_he, info, 1,
                            log=lambda s: None)
        finally:
            K.audit_tasks = audit_tasks
        self.assertFalse(res["gates"]["G1"]["pass"])  # not stage 240's data
        self.assertTrue(res["gates"]["G2"]["pass"])
        self.assertEqual(res["gates"]["G2"]["unlabelled"], 1)
        self.assertIn("A_none labelled", res)
        for arm in K.ARMS:
            self.assertEqual(set(res[arm]), {"whole", "own"})
        self.assertEqual(set(res["rule S"]), {"whole", "own"})
        o = res["rule A"]["audit"]["all"]["42"]["own"]["T1"]["site"]
        self.assertEqual(o["shuffles"], 5)
        self.assertNotIn("null95", res["rule A"]["audit"]["all"]["42"]["shared"]["T1"]["site"])
        self.assertEqual(res["rule A"]["subsets"]["all"]["subjects"], n_tr + n_he - 1)
        text = json.dumps(res, default=float)
        self.assertNotRegex(text, r"S0\d{3}")  # no subject ID in the result
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "score.json"
            path.write_text(json.dumps(res, default=float))
            out = S.rules(path, Path(d) / "rules.txt")
            self.assertEqual(out["tables"], {})
            self.assertIn("nothing is read", (Path(d) / "rules.txt").read_text())
            res["gates"]["G1"]["pass"] = True
            path.write_text(json.dumps(res, default=float))
            out = S.rules(path)
            self.assertEqual(set(out["tables"]), {"whole", "own"})
            self.assertIsNotNone(out["rule A"])


# --- check P ---------------------------------------------------------------------------------------------------------

P_SIZES = (710, 272)
P_MEASURES = 30
P_UNITS = 20
P_CONTENT = 8
P_EXTRA = 12  # the scanner (P1) or anatomy (P2) vector; each seed carries a third of it
P_DRAWS = 20
P_PASS = 0.8
P_DEFAULT = {"rho_z": 0.23, "rho_h": 0.035, "view_noise": 0.30, "extra_scale": 1.0}  # the pilot (NOTES)
P_FAMILIES = 8
P_FAMILY_P = np.array([0.30, 0.20, 0.15, 0.12, 0.10, 0.06, 0.04, 0.03])


def p_sites(rng, n):
    """30 sites of 15-40 subjects, the rest in sites of 2-12 subjects (pooled by the design)."""
    big = rng.integers(15, 41, 30)
    while big.sum() > n - 40:
        big[np.argmax(big)] -= 1
    sizes = list(big)
    left = n - big.sum()
    while left > 0:
        s = int(min(left, rng.integers(2, 13)))
        sizes.append(s)
        left -= s
    site = np.repeat(np.arange(len(sizes)), sizes)
    return rng.permutation(site), len(sizes)


def p_labels(rng, n):
    """The six label families as class indices per subject (raw, before any pooling) and as info rows."""
    site, n_sites = p_sites(rng, n)
    t1_of = rng.choice(P_FAMILIES, n_sites, p=P_FAMILY_P)
    fl_of = rng.choice(P_FAMILIES, n_sites, p=P_FAMILY_P)
    field_of = (rng.random(n_sites) < 0.1).astype(int)
    t1 = np.where(rng.random(n) < 0.1, rng.choice(P_FAMILIES, n, p=P_FAMILY_P), t1_of[site])
    fl = np.where(rng.random(n) < 0.1, rng.choice(P_FAMILIES, n, p=P_FAMILY_P), fl_of[site])
    phase = rng.choice(4, n, p=[0.15, 0.35, 0.35, 0.15])
    adni4 = (phase == 3).astype(int)
    field = field_of[site]
    raw = {"site": site, "t1_protocol": t1, "flair_protocol": fl, "phase": phase, "adni4_protocol": adni4,
           "field_strength": field}
    ids = [f"P{i:04d}" for i in range(n)]
    info = {s: {"site": f"{site[i]:03d}", "t1_protocol": f"t1f{t1[i]}", "flair_protocol": f"flf{fl[i]}",
                "adni4_protocol": ("earlier", "ADNI4")[adni4[i]], "phase": f"ph{phase[i]}",
                "field_strength": ("3.0", "1.5")[field[i]], "diagnosis": None} for i, s in enumerate(ids)}
    return raw, ids, info


def p_world(case, rng, prm):
    """One simulated world: info and ids, reps (three seeds and J), the measures (training, held-out)."""
    n_tr, n_he = P_SIZES
    n = n_tr + n_he
    raw, ids, info = p_labels(rng, n)
    sd = {"site": 1.0, "t1_protocol": 0.5, "flair_protocol": 0.5, "phase": 0.3, "adni4_protocol": 0.3,
          "field_strength": 0.7}
    scanner = sum(rng.standard_normal((int(raw[k].max()) + 1, P_EXTRA))[raw[k]] * sd[k] for k in sd)
    scanner = (scanner - scanner.mean(0)) / scanner.std(0)
    anatomy = rng.standard_normal((n, P_EXTRA))
    extra = scanner if case == "P1" else anatomy
    z = rng.standard_normal((n, P_CONTENT))

    def unit_cols(m):
        return m / np.linalg.norm(m, axis=0, keepdims=True)

    y = (np.sqrt(prm["rho_z"]) * z @ unit_cols(rng.standard_normal((P_CONTENT, P_MEASURES)))
         + np.sqrt(prm["rho_h"]) * extra @ unit_cols(rng.standard_normal((P_EXTRA, P_MEASURES)))
         + np.sqrt(max(1 - prm["rho_z"] - prm["rho_h"], 0.0)) * rng.standard_normal((n, P_MEASURES)))
    reps, wholes = {}, []
    third = P_EXTRA // len(SEEDS)
    for i, s in enumerate(SEEDS):
        mix_z = rng.standard_normal((P_CONTENT, P_UNITS)) / np.sqrt(P_CONTENT)
        mix_h = rng.standard_normal((third, P_UNITS)) / np.sqrt(third) * prm["extra_scale"]
        base = z @ mix_z + extra[:, i * third:(i + 1) * third] @ mix_h
        x = np.stack([base + prm["view_noise"] * rng.standard_normal((n, P_UNITS)) for _ in range(2)])
        reps[f"C_s{s}"] = ("code", P_UNITS, None, x[:, :n_tr], x[:, n_tr:])
        mu, sdv = x[:, :n_tr].mean(1, keepdims=True), x[:, :n_tr].std(1, keepdims=True) + 1e-12
        wholes.append((x - mu) / sdv)
    j = np.concatenate(wholes, axis=2)
    reps["C_J"] = ("joined", j.shape[2], None, j[:, :n_tr], j[:, n_tr:])
    return info, ids, reps, y[:n_tr], y[n_tr:]


P_GROUPS = {"C": [f"C_s{s}" for s in SEEDS], "C_J": ["C_J"]}
P_CONTRASTS = {"J": ("C_J", "C")}


def p_draw(job):
    case, i, prm, pilot = job
    t = time.time()
    rng = np.random.default_rng([255, ("P1", "P2").index(case), i])
    info, ids, reps, x_tr, x_he = p_world(case, rng, prm)
    n_tr, n_he = P_SIZES
    rows_tr, rows_he = np.arange(n_tr), np.arange(n_he)
    mask = {t_: np.ones(P_MEASURES, bool) for t_, _ in K.TABLES}
    none, _, _ = K.none_arm(reps, rows_tr, rows_he, x_tr, x_he, P_GROUPS, P_CONTRASTS, readable=mask)
    row = {"case": case, "draw": i, "setting": prm, "A_none": {
        t_: {"M(W)": none[t_]["M"]["C"]["heldout"]["point"], "Delta_J": none[t_]["delta"]["J"]["heldout"]}
        for t_, _ in K.TABLES}}
    if not pilot:
        acq, classes, pooled = K.acquisition_design(info, ids)
        ys, pred = K.arm_predictions(reps, list(reps), rows_tr, rows_he, np.vstack([x_tr, x_he]), acq)
        row["design"] = {"columns": int(acq.shape[1]), "classes": classes, "pooled share": pooled}
        for arm in ("A_tgt", "A_both"):
            st, pe = K.arm_statistics(ys[arm], pred[arm], n_tr, mask, P_GROUPS, P_CONTRASTS, P_MEASURES)
            row[arm] = {t_: {"M(W)": st[t_]["M"]["C"]["heldout"]["point"], "Delta_J": st[t_]["delta"]["J"]["heldout"]}
                        for t_, _ in K.TABLES}
            if arm == "A_both":
                whole_mw = st["whole"]["M"]["C"]["heldout"]["point"]
                row["rule S"] = {t_: K.rule_s(st[t_], pe[t_], mask[t_], t_, whole_mw) for t_, _ in K.TABLES}
    row["seconds"] = round(time.time() - t, 1)
    return row


def p_summary(rows):
    out = {}
    for case in ("P1", "P2"):
        rr = [r for r in rows if r["case"] == case]
        if not rr:
            continue
        s = {"draws": len(rr)}
        for arm in ("A_none", "A_tgt", "A_both"):
            if arm in rr[0]:
                for t in ("whole", "own"):
                    s[f"{arm} {t} M(W) mean"] = float(np.mean([r[arm][t]["M(W)"] for r in rr]))
                    s[f"{arm} {t} Delta_J mean"] = float(np.mean([r[arm][t]["Delta_J"]["point"] for r in rr]))
        s["unadjusted whole Delta_J >= m_J' share"] = float(np.mean(
            [r["A_none"]["whole"]["Delta_J"]["point"] >= K.MARGINS["whole"] for r in rr]))
        if "rule S" in rr[0]:
            for t in ("whole", "own"):
                verdicts = [r["rule S"][t]["verdict"] for r in rr]
                s[f"rule S {t}"] = {v: verdicts.count(v) / len(rr) for v in sorted(set(verdicts))}
            s["design pooled site share mean"] = float(np.mean([r["design"]["pooled share"]["site"] for r in rr]))
        out[case] = s
    if "P1" in out and "P2" in out and "rule S whole" in out["P1"]:
        p1 = out["P1"]["unadjusted whole Delta_J >= m_J' share"] >= P_PASS and \
            out["P1"]["rule S whole"].get("not shown", 0.0) >= P_PASS
        p2 = out["P2"]["rule S whole"].get("stands", 0.0) >= P_PASS
        out["P1 passes"], out["P2 passes"], out["check P passes"] = p1, p2, p1 and p2
    return out


def run_p(args):
    from multiprocessing import Pool

    prm = dict(P_DEFAULT)
    for kv in args.set or []:
        k, v = kv.split("=")
        prm[k] = float(v)
    pilot = args.pilot
    start = 100 if pilot else 0
    draws = args.draws or (2 if pilot else P_DRAWS)
    jobs = [(case, start + i, prm, pilot) for i in range(draws) for case in ("P1", "P2")]
    out = Path(args.out or (HERE / "sim" / ("pilot.jsonl" if pilot else "checkp.json")))
    out.parent.mkdir(exist_ok=True)
    rows = []
    with Pool(args.workers) as pool:
        for row in pool.imap_unordered(p_draw, jobs):
            rows.append(row)
            a = row["A_none"]["whole"]
            line = (f"{row['case']} draw {row['draw']}: A_none whole M(W) {a['M(W)']:.4f} Delta_J "
                    f"{a['Delta_J']['point']:+.4f}; own M(W) {row['A_none']['own']['M(W)']:.4f} Delta_J "
                    f"{row['A_none']['own']['Delta_J']['point']:+.4f}")
            if "rule S" in row:
                line += f"; rule S whole {row['rule S']['whole']['verdict']}"
            print(line + f" ({row['seconds']} s)", flush=True)
            if pilot:
                with open(out, "a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
    summary = p_summary(rows)
    print(json.dumps(summary, indent=1, default=float))
    if not pilot:
        out.write_text(json.dumps({"setting": prm, "summary": summary, "draws": sorted(
            rows, key=lambda r: (r["case"], r["draw"]))}, indent=1, default=float))
        print(f"WROTE {out}")


if __name__ == "__main__":
    if "--pilot" in sys.argv or "--check-p" in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument("--pilot", action="store_true")
        p.add_argument("--check-p", action="store_true")
        p.add_argument("--draws", type=int)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--set", nargs="*")
        p.add_argument("--out")
        run_p(p.parse_args())
    else:
        unittest.main()
