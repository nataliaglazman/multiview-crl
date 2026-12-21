"""Stage 294's tests (rules in causal/stage294/NOTES.md): the parts, rule A, null check N's worlds and draws, and the
scorer's reading and rules on stand-in data. Everything is made up; no ADNI file is read.

    cd causal/stage294 && PYTHONPATH=.:../stage281:../stage260:../stage251:../stage187:../stage208:../..:\
../../../regional_pilot_20261028/shim:../../../..:../stage222 python -m unittest -q test_score294
"""

import contextlib
import unittest

import numpy as np

import core294 as C


@contextlib.contextmanager
def small_worlds(n=240, n_train=180, units=24, fs=(150, 45, 8, 8)):
    import sim281 as S1
    import sim294 as S

    saved1 = {k: getattr(S1, k) for k in ("N", "N_TRAIN", "UNITS", "FS")}
    saved = {k: getattr(S, k) for k in ("N", "N_TRAIN", "UNITS")}
    S1.N, S1.N_TRAIN, S1.UNITS, S1.FS = n, n_train, units, fs
    S.N, S.N_TRAIN, S.UNITS = n, n_train, units
    try:
        yield S
    finally:
        for k, v in saved1.items():
            setattr(S1, k, v)
        for k, v in saved.items():
            setattr(S, k, v)


def stand_in_reps(n=200, n_train=150, units=12, seed=0, shared=6):
    """Three R_stop and three ae512 seeds: both read the same shared factors; ae512 also reads factors of its own."""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((n, shared))
    own_a = rng.standard_normal((n, 3))
    reps = {}
    for prefix, extra in (("Rstop", None), ("ae512", own_a)):
        for s in C.SEEDS:
            views = []
            for _ in C.VIEWS:
                h = f if extra is None else np.column_stack([f, 2 * extra])
                w = rng.standard_normal((h.shape[1], units))
                views.append(np.tanh(h @ w / np.sqrt(h.shape[1])) + 0.1 * rng.standard_normal((n, units)))
            x = np.stack(views)
            reps[f"{prefix}_s{s}"] = ("code", units, None, x[:, :n_train], x[:, n_train:])
    return reps, f


class TestParts(unittest.TestCase):
    def test_folds(self):
        folds = C.folds_of(1552)
        self.assertEqual(len(folds), 5)
        self.assertTrue(C.check_folds(folds, 1552))
        self.assertFalse(C.check_folds(folds[:4], 1552))
        self.assertFalse(C.check_folds(folds + [folds[0][:1]], 1552))

    def test_one_part(self):
        rng = np.random.default_rng(1)
        n, n_train = 120, 90
        src = rng.standard_normal((n, 8))
        tgt = src @ rng.standard_normal((8, 5)) + 0.5 * rng.standard_normal((n, 5))
        folds = C.folds_of(n)
        alphas = C.ridge_grid()
        z, s, u, rec = C.one_part(tgt, src, n_train, folds, alphas)
        self.assertLess(np.max(np.abs(s + u - z)), 1e-12)
        self.assertLess(rec["gate_p"], 1e-12)
        self.assertGreater(rec["r2_held"], 0.5)
        self.assertTrue(np.allclose(z[:n_train].mean(0), 0, atol=1e-12))
        # the source's scale per unit does not matter (it is standardized on the fitting rows)
        _, s2, _, _ = C.one_part(tgt, src * np.arange(1, 9), n_train, folds, alphas)
        self.assertTrue(np.allclose(s, s2, atol=1e-8))
        # a person's S does not depend on that person's own target
        i = int(folds[2][0])
        tgt2 = tgt.copy()
        tgt2[i] += 100.0
        z3, s3, _, _ = C.one_part(tgt2, src, n_train, folds, alphas)
        # z is re-standardized on the training people, so compare in the same units: undo z's scaling
        scale = tgt[:n_train].std(0) / tgt2[:n_train].std(0)
        shift = (tgt2[:n_train].mean(0) - tgt[:n_train].mean(0)) / tgt[:n_train].std(0)
        if i >= n_train:  # a held-out row leaves the training standardization alone
            self.assertTrue(np.allclose(s3[i], s[i], atol=1e-9))
        else:
            self.assertTrue(np.allclose(s3[i] / scale + shift, s[i], atol=1e-6))

    def test_build_parts(self):
        reps, _ = stand_in_reps()
        new, rec = C.build_parts(reps, 150)
        self.assertEqual(sorted(new), sorted(C.labs("S") + C.labs("U") + C.labs("SAA")))
        self.assertTrue(rec["folds_ok"])
        self.assertLess(rec["gate_p"], 1e-12)
        for s in C.SEEDS:
            for v in range(2):
                z = C.standardize_on(C.bank_rows(reps[f"Rstop_s{s}"], v), np.arange(150))
                total = C.bank_rows(new[f"shared_s{s}"], v) + C.bank_rows(new[f"extra_s{s}"], v)
                self.assertLess(np.max(np.abs(total - z)), 1e-12)
        _, saa, _, _ = C.one_part(C.bank_rows(reps["ae512_s42"], 1), C.bank_rows(reps["ae512_s1"], 1), 150,
                                  C.folds_of(200), C.ridge_grid())
        self.assertTrue(np.allclose(C.bank_rows(new["aeproj_s42"], 1), saa))
        only, _ = C.build_parts(reps, 150, with_extra=False, with_control=False)
        self.assertEqual(sorted(only), sorted(C.labs("S")))


def fake_res(values, boot_values, m):
    """A read_group-like output: per code label and view a held-out kernel read per feature, and resamples."""
    res = {"r2h": {}, "boot": {}}
    for lab, by_view in values.items():
        res["r2h"][lab] = {v: {"kernel": np.asarray(by_view[i], dtype=float)} for i, v in enumerate(C.VIEWS)}
        for i, v in enumerate(C.VIEWS):
            res["boot"][(lab, v)] = np.asarray(boot_values[lab][i], dtype=float)
    return res


class TestRuleA(unittest.TestCase):
    def m(self, r, a, s, spread=0.002, seeds=None):
        rng = np.random.default_rng(5)
        out = {}
        for code, x in (("R", r), ("A", a), ("S", s)):
            b = x + spread * rng.standard_normal(1000)
            out[code] = (x, np.array(seeds[code]) if seeds else np.array([x, x, x]), b)
        return out

    def test_readings(self):
        self.assertEqual(C.rule_a(self.m(0.156, 0.136, 0.154))["reading"], C.LAYOUT)
        self.assertEqual(C.rule_a(self.m(0.156, 0.136, 0.138))["reading"], C.CONTENT)
        self.assertEqual(C.rule_a(self.m(0.156, 0.136, 0.146))["reading"], C.SPLIT)
        self.assertEqual(C.rule_a(self.m(0.136, 0.136, 0.150))["reading"], C.NO_LEAD)
        seeds = {"R": [0.156, 0.156, 0.156], "A": [0.136, 0.136, 0.136], "S": [0.154, 0.154, 0.140]}
        self.assertEqual(C.rule_a(self.m(0.156, 0.136, 0.154, seeds=seeds))["reading"], C.SPLIT)
        r = C.rule_a(self.m(0.156, 0.136, 0.151))
        self.assertAlmostEqual(r["d"], 0.151 - 0.146)
        self.assertAlmostEqual(r["phi"], 0.75)
        self.assertAlmostEqual(r["L"], 0.02)

    def test_m_of_pools_groups(self):
        labs = {c: C.labs(c) for c in ("R",)}
        v1 = {lab: [[0.1, 0.2], [0.3, 0.4]] for lab in labs["R"]}
        b1 = {lab: [np.full((4, 2), 0.1), np.full((4, 2), 0.3)] for lab in labs["R"]}
        v2 = {lab: [[0.5], [0.7]] for lab in labs["R"]}
        b2 = {lab: [np.full((4, 1), 0.5), np.full((4, 1), 0.7)] for lab in labs["R"]}
        point, seeds, boot = C.m_of([fake_res(v1, b1, 2), fake_res(v2, b2, 1)], "R")
        self.assertAlmostEqual(point, np.mean([0.2, 0.3, 0.6]))
        self.assertTrue(np.allclose(seeds, point))
        self.assertTrue(np.allclose(boot, np.mean([0.2, 0.2, 0.6])))

    def test_null_and_pilot(self):
        ok = C.null_passes([C.LAYOUT] * 8 + [C.SPLIT] * 2, C.LAYOUT)
        self.assertTrue(ok["passes"])
        self.assertFalse(C.null_passes([C.LAYOUT] * 9 + [C.CONTENT], C.LAYOUT)["passes"])
        self.assertFalse(C.null_passes([C.CONTENT] * 7 + [C.SPLIT] * 3, C.CONTENT)["passes"])
        self.assertFalse(C.null_passes([C.CONTENT] * 9, C.CONTENT)["passes"])
        self.assertEqual(C.pilot_choice([1, 2, 3], [0.005, 0.018, 0.04]), (2, True))
        self.assertEqual(C.pilot_choice([1, 2], [0.001, 0.05]), (1, False))


class TestWorlds(unittest.TestCase):
    def test_world_0_is_sim281(self):
        import sim281 as S1

        with small_worlds() as S:
            _, z, _, reps = S.world(7, "0")
            _, z1, reps1 = S1.world(7)
            self.assertTrue(np.array_equal(z, z1))
            for s, (r, a) in zip(C.SEEDS, zip(S1.labels_of("R"), S1.labels_of("A"))):
                self.assertTrue(np.array_equal(reps[f"Rstop_s{s}"][3], reps1[r][3]))
                self.assertTrue(np.array_equal(reps[f"ae512_s{s}"][4], reps1[a][4]))

    def test_kinds(self):
        with small_worlds() as S:
            _, _, _, r0 = S.world(7, "0")
            _, _, _, rl = S.world(7, "L", c_a=2.0)
            _, _, _, rc = S.world(7, "C")
            self.assertTrue(np.array_equal(rl["Rstop_s42"][3], r0["Rstop_s42"][3]))  # L changes ae512's codes only
            self.assertFalse(np.array_equal(rl["ae512_s42"][3], r0["ae512_s42"][3]))
            self.assertFalse(np.array_equal(rc["Rstop_s42"][3], r0["Rstop_s42"][3]))

    def test_content_features_use_r_factors(self):
        with small_worlds(n=600, n_train=450, fs=(500, 150, 30, 30)) as S:
            rng, z, x_r, _ = S.world(3, "C")
            rows, y = S.features(rng, z, x_r, "C", 0.5)
            fit = np.linalg.lstsq(np.column_stack([np.ones(len(rows)), x_r[rows]]), y, rcond=None)[0]
            r2 = 1 - ((y - np.column_stack([np.ones(len(rows)), x_r[rows]]) @ fit) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
            rng0, z0, x0, _ = S.world(3, "L", c_a=2.0)
            rows0, y0 = S.features(rng0, z0, x0, "L", None)
            fit0 = np.linalg.lstsq(np.column_stack([np.ones(len(rows0)), x0[rows0]]), y0, rcond=None)[0]
            r20 = 1 - ((y0 - np.column_stack([np.ones(len(rows0)), x0[rows0]]) @ fit0) ** 2).sum(0) / ((y0 - y0.mean(0)) ** 2).sum(0)
            self.assertGreater(np.mean(r2), np.mean(r20) + 0.03)

    def test_small_draw(self):
        with small_worlds() as S:
            out = S.one_draw(11, "L", c_a=2.0)
            self.assertIn(out["reading"], (C.LAYOUT, C.CONTENT, C.SPLIT, C.NO_LEAD))
            self.assertTrue(out["folds_ok"])
            self.assertLess(out["gate_p"], 1e-12)
            self.assertEqual(len(out["d_seeds"]), 3)


def stand_in_score(tmp, seed=0):
    """A stand-in score.json, read the way score294.score reads (the parts, two FreeSurfer-like tables on the same
    people and resamples, one clinical-like group with an acquisition block), and stage 281-like references."""
    import json

    import core281 as C1
    import score294 as SC

    reps, f = stand_in_reps(seed=seed)
    parts, record = C.build_parts(reps, 150)
    reps.update(parts)
    rng = np.random.default_rng(seed + 1)
    rows = np.sort(np.concatenate([rng.choice(150, 110, replace=False), 150 + rng.choice(50, 50, replace=False)]))
    wide = C1.predict_k("wide")
    sc = {"subjects": {"train": 150, "heldout": 50}, "steps": {f"Rstop_s{s}": v for s, v in zip((42, 1, 2), (8000, 16000, 8000))},
          "stage272_stops": {"42": 8000, "1": 16000, "2": 8000}, "parts": record, "freesurfer": {}}
    refs = {"freesurfer": {}, "clinical": {}}
    for key in ("whole", "own"):
        y = f[rows] @ rng.standard_normal((f.shape[1], 6)) + rng.standard_normal((len(rows), 6))
        res = C1.read_group(reps, rows, 150, y, wide, labels=SC.ALL, boot_seed=C1.BOOT_SEED_FS)
        names = [f"{key}{j}" for j in range(6)]
        feats = SC.group_features(res, names, SC.FS_FAMILY[key])
        sc["freesurfer"][key] = {"features": feats, "M": SC.m_record(res), "settings": {}}
        refs["freesurfer"][key] = {"features": [{"name": x["name"], "R": x["R"]["r"], "A": x["A"]["r"]} for x in feats]}
    crow = np.arange(20, 200)
    cov = np.eye(4)[rng.integers(0, 4, len(crow))]
    y = f[crow] @ rng.standard_normal((f.shape[1], 3)) + rng.standard_normal((len(crow), 3))
    res = C1.read_group(reps, crow, 150, y, wide, cov=cov, labels=SC.ALL, boot_seed=C1.BOOT_SEED)
    feats = SC.group_features(res, ["c0", "c1", "c2"], {"c0": "white matter", "c1": "white matter", "c2": "fluids and PET"})
    sc["clinical"] = {"features": feats, "groups": [{"labels": ["c0", "c1", "c2"], "n": res["n"], "held": res["held"],
                                                     "in_rules": True, "M": SC.m_record(res)}]}
    refs["clinical"] = {"features": [{"name": x["name"], "R": x["R"]["r"], "A": x["A"]["r"]} for x in feats]}
    paths = {}
    for name, obj in (("score", sc), ("refs", refs)):
        paths[name] = f"{tmp}/{name}.json"
        with open(paths[name], "w") as fh:
            json.dump(obj, fh)
    sim = {"draws": {"L": 10, "C": 10}, "readable": True,
           "L": {"c_a": 2.0, "right": 9, "of": 10, "wrong": 0, "passes": True},
           "C": {"q": 0.1, "right": 10, "of": 10, "wrong": 0, "passes": True}}
    paths["sim"] = f"{tmp}/sim.json"
    with open(paths["sim"], "w") as fh:
        json.dump(sim, fh)
    return sc, refs, paths, res


class TestScorer(unittest.TestCase):
    def test_group_features_match_stage281(self):
        import tempfile

        import core281 as C1

        with tempfile.TemporaryDirectory() as tmp:
            sc, _, _, res = stand_in_score(tmp)
            ref = C1.features(res, ["c0", "c1", "c2"], C.labs("R"), C.labs("A"))
            for mine, theirs in zip(sc["clinical"]["features"], ref):
                self.assertEqual(mine["R"]["r"], theirs["R"])
                self.assertEqual(mine["A"]["seeds"], theirs["A_seeds"])
            m = sc["freesurfer"]["whole"]["M"]
            self.assertEqual(sorted(m), sorted(C.CODES))
            self.assertEqual(len(m["S"]["boot"]), 1000)
            self.assertAlmostEqual(m["R"]["mean"], np.mean([x["R"]["r"] for x in sc["freesurfer"]["whole"]["features"]]))

    def test_rules_end_to_end(self):
        import json
        import tempfile
        from pathlib import Path

        import score294 as SC

        saved = SC.PEOPLE
        SC.PEOPLE = {"train": 150, "heldout": 50}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                sc, refs, paths, _ = stand_in_score(tmp)
                out = SC.rules(paths["score"], paths["sim"], paths["refs"], tmp)
                self.assertTrue(all(g["passes"] for g in out["gates"].values()), out["gates"])
                self.assertIn(out["verdict"], (C.LAYOUT, C.CONTENT, C.SPLIT, C.NO_LEAD))
                self.assertTrue((Path(tmp) / "labels.png").exists() and (Path(tmp) / "labels.csv").exists())
                both = [sc["freesurfer"][k]["M"] for k in ("whole", "own")]
                pooled = SC.pooled(both)
                self.assertAlmostEqual(pooled["R"][0], np.mean([x["R"]["r"] for k in ("whole", "own")
                                                               for x in sc["freesurfer"][k]["features"]]))
                # gate R fails when a reference moves; gate S fails on a subject ID; gate N on an unfinished check
                refs["freesurfer"]["own"]["features"][2]["A"] += 1e-4
                Path(paths["refs"]).write_text(json.dumps(refs))
                self.assertFalse(SC.rules(paths["score"], paths["sim"], paths["refs"], tmp)["gates"]["R"]["passes"])
                sc["note"] = "002_S_0413"
                Path(paths["score"]).write_text(json.dumps(sc))
                self.assertFalse(SC.gate_s(paths["score"])["passes"])
                self.assertFalse(SC.gate_n({"draws": {"L": 10, "C": 9}, "readable": True})["passes"])
                bad = dict(sc, parts=dict(sc["parts"], gate_p=1e-6))
                self.assertFalse(SC.gate_p(bad)["passes"])
        finally:
            SC.PEOPLE = saved


if __name__ == "__main__":
    unittest.main()
