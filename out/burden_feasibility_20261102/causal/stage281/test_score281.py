"""Tests for stage 281's reader and rules (core281.py) and scorer (score281.py). Torch-free; stand-in data only (no ADNI
data).

    cd out/burden_feasibility_20261102/causal/stage281 && PYTHONPATH=.:../stage260:../stage251:../stage187:../stage208:\
../..:../../../regional_pilot_20261028/shim OMP_NUM_THREADS=4 ~/miniconda3/envs/monai_env/bin/python -m unittest test_score281

The cluster's score() runs end to end on stand-in exports, with the FreeSurfer table, the image components, the
acquisition table and the label builders replaced by stand-ins in their formats; rules() then reads its output.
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

import adni_anchors as A
import code_to_code as T
import core281 as C
import new_labels as NL
import recross as RC
import score260
import score281 as P

N_TRAIN, N_VAL, N_TEST = 150, 30, 20
N_ALL = N_TRAIN + N_VAL + N_TEST
IDS = np.array([f"S{i:04d}" for i in range(N_ALL)])


def rep_of(x):
    """A representation tuple (as adni_anchors.representations gives) from x (2, people, units)."""
    return ("code", x.shape[2], None, x[:, :N_TRAIN], x[:, N_TRAIN:])


def stand_in_reps(rng, z, strong, weak, units=12):
    """R codes read z well (strong) or not (weak); A codes the other way; the twin is noise; the image reads z."""

    def code(signal):
        views = []
        for _ in C.VIEWS:
            w = rng.standard_normal((z.shape[1], units))
            views.append(np.tanh(signal * z @ w) + rng.standard_normal((len(z), units)))
        return np.stack(views)

    reps = {}
    for s in C.SEEDS:
        reps[f"Rstop_s{s}"] = rep_of(code(strong))
        reps[f"ae512_s{s}"] = rep_of(code(weak))
        reps[f"ae512_s{s}@untrained"] = rep_of(code(0.0))
    reps["image"] = rep_of(code(1.0))
    return reps


class TestCell(unittest.TestCase):
    def test_cells(self):
        hi_seeds, lo_seeds = [0.18, 0.20, 0.22], [0.04, 0.05, 0.06]
        self.assertEqual(C.cell(0.20, 0.05, 0.02, 0.25, hi_seeds, lo_seeds), C.CONTRASTIVE)
        self.assertEqual(C.cell(0.05, 0.20, -0.25, -0.02, lo_seeds, hi_seeds), C.AUTOENCODER)
        self.assertEqual(C.cell(0.10, 0.04, 0.01, 0.1, [0.10, 0.11, 0.12], [0.03, 0.04, 0.05]), C.CONTRASTIVE)  # at .10
        self.assertEqual(C.cell(0.12, 0.09, 0.01, 0.1, hi_seeds, lo_seeds), C.UNRESOLVED)  # margin .03
        self.assertEqual(C.cell(0.20, 0.05, -0.01, 0.25, hi_seeds, lo_seeds), C.UNRESOLVED)  # interval touches 0
        self.assertEqual(C.cell(0.20, 0.05, 0.02, 0.25, [0.04, 0.20, 0.22], [0.03, 0.05, 0.06]), C.UNRESOLVED)  # seeds
        self.assertEqual(C.cell(0.20, 0.30, -0.3, 0.1, hi_seeds, hi_seeds), C.BOTH)
        self.assertEqual(C.cell(0.02, 0.09, -0.1, 0.1, lo_seeds, lo_seeds), C.NEITHER)
        self.assertEqual(C.cell(float("nan"), 0.05, 0.0, 0.1, hi_seeds, lo_seeds), C.NOT_FINITE)
        self.assertEqual(C.cell(0.20, 0.05, 0.02, 0.25, hi_seeds, [0.04, float("-inf"), 0.06]), C.NOT_FINITE)

    def test_counts(self):
        rows = [{"cell": C.CONTRASTIVE, "x": 1}, {"cell": C.BOTH, "x": 0}, {"cell": C.NOT_FINITE, "x": 1}]
        self.assertEqual(C.counts(rows)[C.CONTRASTIVE], 1)
        self.assertEqual(C.counts(rows)[C.NOT_FINITE], 1)
        self.assertNotIn(C.NOT_FINITE, C.counts(rows, lambda r: r["cell"] != C.NOT_FINITE))
        self.assertEqual(C.counts(rows, lambda r: r["x"] == 0), {**{c: 0 for c in C.CELLS}, C.BOTH: 1})


class TestFeatures(unittest.TestCase):
    def test_statistics(self):
        rng = np.random.default_rng(0)
        labs_r, labs_a = ["r1", "r2", "r3"], ["a1", "a2", "a3"]
        res = {"r2h": {}, "boot": {}}
        vals = {}
        for i, lab in enumerate(labs_r + labs_a):
            for v, view in enumerate(C.VIEWS):
                x = rng.uniform(-0.1, 0.5, 4)
                vals[(lab, view)] = x
                res["r2h"].setdefault(lab, {})[view] = {"kernel": x, "linear": x - 0.01}
                res["boot"][(lab, view)] = x + 0.02 * rng.standard_normal((1000, 4))
        feats = C.features(res, list("abcd"), labs_r, labs_a)
        each_r = np.array([[vals[(lab, v)] for v in C.VIEWS] for lab in labs_r]).mean(1)
        each_a = np.array([[vals[(lab, v)] for v in C.VIEWS] for lab in labs_a]).mean(1)
        boot_r = np.median([np.mean([res["boot"][(lab, v)] for v in C.VIEWS], 0) for lab in labs_r], 0)
        boot_a = np.median([np.mean([res["boot"][(lab, v)] for v in C.VIEWS], 0) for lab in labs_a], 0)
        lo, hi = np.percentile(boot_r - boot_a, [2.5, 97.5], axis=0)
        for j, f in enumerate(feats):
            self.assertAlmostEqual(f["R"], np.median(each_r[:, j]))
            self.assertAlmostEqual(f["A"], np.median(each_a[:, j]))
            self.assertAlmostEqual(f["delta"], f["R"] - f["A"])
            self.assertAlmostEqual(f["lo"], lo[j])
            self.assertAlmostEqual(f["hi"], hi[j])
            self.assertEqual(f["R_seeds"], [float(x) for x in each_r[:, j]])
            self.assertEqual(f["cell"], C.cell(f["R"], f["A"], f["lo"], f["hi"], f["R_seeds"], f["A_seeds"]))


class TestReader(unittest.TestCase):
    def test_old_grid_is_recross(self):
        """core281's reader with the old grid (and its per-label counting installed) predicts as recross.cross_predict."""
        rng = np.random.default_rng(1)
        x, y = rng.standard_normal((150, 10)), rng.standard_normal((150, 3))
        y[:, 0] += np.tanh(x[:, 0])
        folds = T.fold_list(150)
        ys_c, p_c = C.cross_predict(x, y, folds, C.predict_k("old"))
        self.assertTrue(getattr(score260.note, "stage281", False))
        ys_r, p_r = RC.cross_predict(x, y, folds, standardize_y=False)
        np.testing.assert_array_equal(ys_c, ys_r)
        for ro in T.READOUTS:
            np.testing.assert_allclose(p_c[ro], p_r[ro], rtol=0, atol=1e-10)

    def test_adjustment_is_stage_173s(self):
        rng = np.random.default_rng(2)
        x, y = rng.standard_normal((120, 6)), rng.standard_normal((120, 2))
        cov = np.eye(5)[rng.integers(0, 5, 120)]
        y += cov @ rng.standard_normal((5, 2))
        folds = T.fold_list(120)
        ys, _ = C.cross_predict(x, y, folds, C.predict_k("old"), cov=cov)
        ya, _, yr, _ = NL.cross_read(x, y, cov, folds)
        np.testing.assert_allclose(ys, ya, atol=1e-10)
        self.assertFalse(np.allclose(ys, yr))

    def test_read_group(self):
        rng = np.random.default_rng(3)
        z = rng.standard_normal((N_ALL, 2))
        reps = stand_in_reps(rng, z, 1.0, 0.0, units=6)
        rows = np.sort(rng.choice(N_ALL, 120, replace=False))
        y = np.column_stack([z[rows, 0], rng.standard_normal(len(rows))])
        with self.assertRaises(ValueError):
            C.read_group(reps, rows[::-1], N_TRAIN, y, C.predict_k("old"), labels=["image"])
        score260.RECORD.clear()
        res = C.read_group(reps, rows, N_TRAIN, y, C.predict_k("old"), labels=["image", "Rstop_s42"])
        self.assertEqual(res["n"], 120)
        self.assertEqual(res["held"], int((rows >= N_TRAIN).sum()))
        self.assertEqual(res["boot"][("image", "T1")].shape, (A.BOOT, 2))
        self.assertIsNone(C.COLUMNS["on"])
        for lab in ("image", "Rstop_s42"):
            self.assertEqual(set(res["ends"][lab]), set(C.ENDS))
            for v in res["ends"][lab].values():
                self.assertEqual(v.shape, (2,))
                self.assertTrue(np.all((v >= 0) & (v <= 1)))
            fits = score260.RECORD[lab]["setting"].sum()
            self.assertEqual(fits, len(C.VIEWS) * T.FOLDS * 2)  # every fit counted once per label
        ends = C.ends_of(res, ["image"], 0)
        self.assertEqual(set(ends), set(C.ENDS))
        self.assertIsNone(C.ends_of(res, ["missing"], 0))
        self.assertEqual(C.at_end({k: (0.6 if k == "gamma_high" else 0.1) for k in C.ENDS}), ["gamma_high"])


class TestPositiveControl(unittest.TestCase):
    """A feature one code reads and the other does not lands in that code's cell; a noise label in neither."""

    def run_world(self, strong, weak):
        rng = np.random.default_rng(4)
        z = rng.standard_normal((N_ALL, 2))
        reps = stand_in_reps(rng, z, strong, weak)
        rows = np.arange(N_ALL)
        y = np.column_stack([z[:, 0] + 0.3 * rng.standard_normal(N_ALL), rng.standard_normal(N_ALL)])
        res = C.read_group(reps, rows, N_TRAIN, y, C.predict_k("old"), labels=P.ALL, boot_seed=C.BOOT_SEED)
        return P.group_features(res, ["signal", "noise"], "test family")

    def test_contrastive_only(self):
        feats = self.run_world(1.0, 0.0)
        self.assertEqual(feats[0]["cell"], C.CONTRASTIVE, feats[0])
        self.assertEqual(feats[1]["cell"], C.NEITHER, feats[1])
        f = feats[0]
        self.assertLess(f["twin"], C.BAR)
        self.assertGreater(f["image"], C.BAR)
        self.assertEqual(P.what_training_did(f), "the untrained network does not read it; contrastive training put it in")
        self.assertTrue(f["in_rules"])
        self.assertEqual(f["held"], N_VAL + N_TEST)
        self.assertEqual(set(f["ends"]), {"R", "A"})
        for key in ("R_ridge", "A_ridge", "R_all", "A_all", "twin_views", "image_views"):
            self.assertIn(key, f)

    def test_autoencoder_only(self):
        feats = self.run_world(0.0, 1.0)
        self.assertEqual(feats[0]["cell"], C.AUTOENCODER, feats[0])
        self.assertEqual(feats[1]["cell"], C.NEITHER, feats[1])


class TestGroups(unittest.TestCase):
    def test_groups_of(self):
        ids = np.array(["a", "b", "c", "d"])
        values = {"a": {"x": 1, "y": 2, "centiloid": 3}, "b": {"x": 1, "y": 2, "centiloid": 3}, "c": {"x": 1},
                  "d": {"x": 1, "y": 2}}
        acq = {"a": [1], "b": [1], "c": [1]}  # d has no acquisition row
        got = {(tuple(r), t): ts for r, t, ts in P.groups_of(values, ids, acq, ["centiloid", "x", "y"])}
        self.assertEqual(got, {((0, 1), True): ["centiloid"], ((0, 1, 2), False): ["x"], ((0, 1), False): ["y"]})


def fake_builders(collide=False):
    """Stand-in label builders in the four stages' formats."""
    ids = [f"S{i:04d}" for i in range(N_ALL)]
    rng = np.random.default_rng(5)
    v142 = {s: {"age": float(70 + i % 9), "mmse": float("nan") if i % 7 == 0 else 28.0} for i, s in enumerate(ids)}
    v146 = {s: {"cdrsb": float(i % 5), "tau_entorhinal": 1.2, "left_handed": float(i % 2)} for i, s in enumerate(ids)}
    if collide:
        v146[ids[0]]["age"] = 1.0
    v173 = {s: {"wmh_ucd": 0.1 * i, "fa_mcp": 0.5, "centiloid": 10.0, "sbp": 120.0} for i, s in enumerate(ids)}
    icv = rng.normal(14.0, 0.1, N_ALL)
    ashs = {s: {"icv": icv[i], "y": 0.8 * icv[i] + rng.normal(0, 0.05, 14)} for i, s in enumerate(ids) if i % 3}
    ashs["NOT_IN_BANK"] = {"icv": 14.0, "y": np.zeros(14)}
    mods = {
        "added_value": types.SimpleNamespace(clinical=lambda *a: (v142, {"main": N_ALL, "age": N_ALL})),
        "biomarker_graph": types.SimpleNamespace(main_subjects=lambda *a: {s: (None, "train") for s in ids}),
        "more_labels": types.SimpleNamespace(targets=lambda *a: (v146, {"cdrsb": N_ALL})),
        "new_labels": types.SimpleNamespace(labels=lambda *a: (v173, {s: "FBP" for s in ids}, {"subjects": N_ALL}),
                                            tracer_onehot=NL.tracer_onehot),
        "subfields208": types.SimpleNamespace(match_ashs=lambda *a: (ashs, {"QC at least 2 on both sides": len(ashs)},
                                                                     {}),
                                              bank_scans=lambda *a: {}, SUBFIELDS=tuple(f"X_{j}" for j in range(14))),
    }
    return mods, ids, ashs


class TestClinicalLabels(unittest.TestCase):
    def test_builders_joined(self):
        mods, ids, ashs = fake_builders()
        train = ids[:N_TRAIN]
        a = SimpleNamespace(**{k: None for k in ("anchors", "manifest", "demographics", "apoe", "plasma", "mmse",
                                                  "tables146", "tables173", "ashs")})
        with mock.patch.dict(sys.modules, mods):
            values, family, tracer, counts = P.clinical_labels(a, ids, train)
        self.assertEqual(family["age"], P.PERSON)
        self.assertEqual(family["mmse"], P.COGNITION)
        self.assertEqual(family["cdrsb"], P.COGNITION)
        self.assertEqual(family["tau_entorhinal"], P.FLUIDS)
        self.assertEqual(family["left_handed"], P.PERSON)
        self.assertEqual(family["wmh_ucd"], P.WHITE)
        self.assertEqual(family["fa_mcp"], P.WHITE)
        self.assertEqual(family["centiloid"], P.FLUIDS)
        self.assertEqual(family["sbp"], P.PERSON)
        self.assertEqual(family["ashs_x_0"], P.SUBFIELDS)
        self.assertNotIn("mmse", values[ids[0]])  # not finite: dropped
        self.assertIn("mmse", values[ids[1]])
        fit = [s for s in train if s in ashs]
        self.assertEqual(counts["ashs_fit"], len(fit))
        icv = np.array([ashs[s]["icv"] for s in fit])
        for j in (0, 13):
            slope, intercept = np.polyfit(icv, np.array([ashs[s]["y"][j] for s in fit]), 1)
            s = ids[1]
            self.assertAlmostEqual(values[s][f"ashs_x_{j}"], ashs[s]["y"][j] - (intercept + slope * ashs[s]["icv"]))
            resid = [values[s][f"ashs_x_{j}"] for s in fit]
            self.assertAlmostEqual(float(np.mean(resid)), 0.0, places=8)
        self.assertNotIn("ashs_x_0", values[ids[0]])  # no ASHS row
        self.assertNotIn("NOT_IN_BANK", values)
        self.assertEqual(set(counts), {"142", "146", "173", "208", "ashs_fit"})

    def test_collision_refused(self):
        mods, ids, _ = fake_builders(collide=True)
        a = SimpleNamespace(**{k: None for k in ("anchors", "manifest", "demographics", "apoe", "plasma", "mmse",
                                                  "tables146", "tables173", "ashs")})
        with mock.patch.dict(sys.modules, mods), self.assertRaises(SystemExit):
            P.clinical_labels(a, ids, ids[:N_TRAIN])


# --- the cluster's score() end to end on stand-ins, then the rules ------------------------------------------------------


def write_export(path, x, step=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps({"step": step} if step is not None else {})
    np.savez(path, ids_train=IDS[:N_TRAIN], ids_val=IDS[N_TRAIN:N_TRAIN + N_VAL], ids_test=IDS[N_TRAIN + N_VAL:],
             code_train=x[:, :N_TRAIN], code_val=x[:, N_TRAIN:N_TRAIN + N_VAL], code_test=x[:, N_TRAIN + N_VAL:],
             meta=meta)


REF_COUNTS = {"142": {"main": N_ALL, "age": N_ALL}, "146": {"cdrsb": N_ALL}, "173": {"subjects": N_ALL},
              "208": {"QC at least 2 on both sides": 133, "within the window": 140}}


def write_refs(root, counts=REF_COUNTS, stops=None):
    root = Path(root)
    for stage, key in (("142", "counts"), ("146", "counts"), ("173", "counts")):
        (root / f"stage{stage}").mkdir(parents=True, exist_ok=True)
        (root / f"stage{stage}" / "score.json").write_text(json.dumps({key: counts[stage]}))
    (root / "stage208").mkdir(parents=True, exist_ok=True)
    (root / "stage208" / "score.json").write_text(json.dumps({"subjects": {"ashs": counts["208"]}}))
    (root / "stage272").mkdir(parents=True, exist_ok=True)
    (root / "stage272" / "score.json").write_text(json.dumps({"stops": stops or {str(k): v for k, v in P.STOPS.items()}}))


def write_sim(path, counts=(0, 1, 0, 2, 1, 0)):
    Path(path).write_text(json.dumps({"false_counts": list(counts), "n95": max(counts),
                                      "settings": {"MARGIN": C.MARGIN, "BAR": C.BAR}}))


class TestScoreAndRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rng = np.random.default_rng(6)
        z = rng.standard_normal((N_ALL, 8))

        def code(signal, units=10):
            views = []
            for _ in C.VIEWS:
                w = rng.standard_normal((8, units)) / 2
                views.append(np.tanh(z @ (w * signal[:, None])) + 0.5 * rng.standard_normal((N_ALL, units)))
            return np.stack(views).astype(np.float32)

        adni = root / "adni"
        for s in C.SEEDS:
            write_export(adni / P.PATHS["R"].format(s, P.STOPS[s] // 1000), code(np.repeat([1.0, 1.0, 0.0], [4, 2, 2])),
                         step=P.STOPS[s])
            write_export(adni / P.PATHS["A"].format(s), code(np.repeat([1.0, 0.0, 1.0], [4, 2, 2])))
            write_export(adni / P.PATHS["twin"].format(s), code(np.zeros(8)))
        write_refs(adni)  # adni/stage272/score.json (its stops)
        image = code(np.ones(8), units=24)
        scores = {"train": image[:, :N_TRAIN], "val": image[:, N_TRAIN:N_TRAIN + N_VAL],
                  "test": image[:, N_TRAIN + N_VAL:], "ids_train": IDS[:N_TRAIN],
                  "ids_val": IDS[N_TRAIN:N_TRAIN + N_VAL], "ids_test": IDS[N_TRAIN + N_VAL:]}
        # FreeSurfer stand-in: 12 measures on 120 training and 45 held-out people
        rows_tr = np.sort(rng.choice(N_TRAIN, 120, replace=False))
        rows_he = np.sort(rng.choice(N_VAL + N_TEST, 45, replace=False))
        x_all = z @ rng.standard_normal((8, 12)) + 0.3 * rng.standard_normal((N_ALL, 12))
        names = [f"ST{j}SV" for j in range(12)]
        table = (names, rows_tr, rows_he, x_all[rows_tr], x_all[N_TRAIN + rows_he], {}, [])
        # clinical stand-ins: three labels on everyone, one on a subset, two amyloid labels, one too small
        values = {s: {} for s in IDS}
        for i, s in enumerate(IDS):
            values[s]["mmse"] = float(z[i, 1] + 0.5 * rng.standard_normal())
            values[s]["age"] = float(z[i, 2] + 0.5 * rng.standard_normal())
            values[s]["centiloid"] = float(z[i, 0] + 0.5 * rng.standard_normal())
            if i % 4:
                values[s]["wmh_ucd"] = float(z[i, 2] + rng.standard_normal())
            if i % 3:
                values[s]["amyloid_positive"] = float(z[i, 0] > 0)
            if i < 60:
                values[s]["mh_cardiac"] = float(i % 2)
        family = {"mmse": P.COGNITION, "age": P.PERSON, "centiloid": P.FLUIDS, "wmh_ucd": P.WHITE,
                  "amyloid_positive": P.FLUIDS, "mh_cardiac": P.PERSON}
        tracer = {s: ("FBB" if i % 2 else "FBP") for i, s in enumerate(IDS)}
        counts = dict(REF_COUNTS, ashs_fit=90)
        acq = {s: np.eye(4)[i % 4] for i, s in enumerate(IDS)}
        cls.a = SimpleNamespace(adni=str(adni), bank2="stand-in", anchors=None, freesurfer=None, manifest=None,
                                demographics=None, apoe=None, plasma=None, mmse=None, tables146=None, tables173=None,
                                ashs=None)
        cls.score_path = root / "score.json"
        cls.people = mock.patch.dict(P.PEOPLE, {"train": N_TRAIN, "heldout": N_VAL + N_TEST})
        cls.people.start()
        with mock.patch.object(A, "image_scores", lambda bank: scores), \
                mock.patch.object(A, "load_anchors", lambda *a, **k: ({s: 0 for s in IDS}, set(IDS), None)), \
                mock.patch("shared_measures.raw_measures", lambda *a: ({}, [], {})), \
                mock.patch("own_parts.table", lambda *a: table), \
                mock.patch.object(P, "clinical_labels", lambda *a: (values, family, tracer, counts)), \
                mock.patch("swap_tests.acquisition_table", lambda *a: acq):
            P.score(cls.score_path, cls.a)
        cls.sc = json.loads(cls.score_path.read_text())
        cls.refs = root / "refs"
        write_refs(cls.refs)
        cls.sim = root / "sim.json"
        write_sim(cls.sim)
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.people.stop()
        cls.tmp.cleanup()

    def test_score_layout(self):
        sc = self.sc
        self.assertEqual(sc["subjects"], {"train": N_TRAIN, "heldout": N_VAL + N_TEST})
        self.assertEqual(sc["steps"], {f"Rstop_s{s}": P.STOPS[s] for s in C.SEEDS})
        self.assertEqual({int(k): v for k, v in sc["stage272_stops"].items()}, P.STOPS)
        self.assertEqual(sorted(sc["codes"]), sorted(P.ALL))
        self.assertEqual(sc["freesurfer"]["people"], {"train": 120, "heldout": 45})
        for key in P.TABLES:
            blk = sc["freesurfer"][key]
            self.assertEqual(len(blk["features"]), 12)
            self.assertEqual(set(blk["gate"]["M"]), {"R", "A"})
            self.assertGreater(blk["settings"]["all"]["fits"], 0)
            f = blk["features"][0]
            self.assertEqual(f["family"], P.FS_FAMILY[key])
            self.assertEqual(f["held"], 45)
            self.assertFalse(f["in_rules"])  # 45 held out < 50: described only
            self.assertIn("image_readable_old", f)
            self.assertIn("label", f)
        clin = sc["clinical"]
        names = [f["name"] for f in clin["features"]]
        self.assertEqual(sorted(names), sorted(["mmse", "age", "centiloid", "wmh_ucd", "amyloid_positive"]))
        self.assertEqual(clin["skipped"], {"mh_cardiac": 60})
        by = {tuple(g["labels"]): g for g in clin["groups"]}
        self.assertEqual(by[("centiloid",)]["tracer"], True)
        self.assertEqual(by[("amyloid_positive",)]["tracer"], True)
        self.assertFalse(next(f for f in clin["features"] if f["name"] == "wmh_ucd")["in_rules"])  # 38 held out
        self.assertEqual(by[("age", "mmse")]["n"], N_ALL)
        self.assertEqual(sc["labels"]["acquisition_columns"], 4)
        mm = next(f for f in clin["features"] if f["name"] == "mmse")
        self.assertTrue(mm["in_rules"])
        self.assertEqual(mm["held"], N_VAL + N_TEST)
        self.assertNotRegex(self.score_path.read_text(), P.SUBJECT_ID)

    def test_gate_r_old_reader(self):
        """Gate R's M is the old reader's: stage 187's per_measure over the image-readable measures."""
        for key in P.TABLES:
            gate = self.sc["freesurfer"][key]["gate"]
            self.assertGreaterEqual(gate["readable"], 3)
            for c in ("R", "A"):
                self.assertTrue(np.isfinite(gate["M"][c]))
            self.assertEqual(set(gate["settings"]["all"]), set(self.sc["freesurfer"][key]["settings"]["all"]))

    def rules(self, sim=None, refs=None, gate_r=None, **kw):
        sim = sim or self.sim
        refs = refs or self.refs
        gate_r = gate_r or {c: {key: self.sc["freesurfer"][key]["gate"]["M"][c] for key in P.TABLES} for c in ("R", "A")}
        with mock.patch.dict(P.GATE_R, gate_r), mock.patch("sys.stdout"):
            return P.rules(self.score_path, sim, refs, **kw)

    def test_rules_end_to_end(self):
        out = self.root / "out"
        out.mkdir(exist_ok=True)
        v = self.rules(summary_path=out / "rules.txt", json_path=out / "rules.json", figure_path=out / "features.png")
        self.assertTrue(v["pass"], v["gates"])
        self.assertEqual(v["n95"], 2)
        self.assertEqual(v["in_rules"], 3)  # the clinical labels with 50 held out; FreeSurfer's 45 are described
        self.assertEqual(v["features"], 24 + 5)
        self.assertEqual(sum(v["cells"].values()), 3)
        self.assertEqual(v["reading_C"], P.reading(v["N_C"], 2, "C"))
        text = (out / "rules.txt").read_text()
        self.assertIn("-- gates", text)
        self.assertIn("grid ends", text)
        self.assertIn("R_stop", text)
        self.assertTrue((out / "features.png").exists())
        csv_text = (out / "features.csv").read_text().splitlines()
        self.assertEqual(len(csv_text), 1 + 3)
        self.assertEqual(json.loads((out / "rules.json").read_text())["N_C"], v["N_C"])
        ruled = [f for f in P.all_features(self.sc) if f["in_rules"]]
        self.assertEqual(v["ae512_fails"]["features"], sum(f["A"] < C.BAR for f in ruled))
        self.assertEqual(v["ae512_fails"]["listed"], v["N_C"])
        self.assertEqual(v["R_stop_fails"]["listed"], v["N_A"])
        self.assertIn("described: ae512 fails", text)

    def test_rules_refuse_on_failed_gates(self):
        v = self.rules(gate_r={c: {key: 0.9 for key in P.TABLES} for c in ("R", "A")})
        self.assertFalse(v["pass"])
        self.assertNotIn("N_C", v)
        refs = self.root / "refs_other"
        write_refs(refs, counts=dict(REF_COUNTS, **{"146": {"cdrsb": N_ALL - 1}}))
        v = self.rules(refs=refs)
        self.assertFalse(v["gates"]["L"]["146"]["ok"])
        self.assertFalse(v["pass"])
        sim = self.root / "sim_short.json"
        write_sim(sim, counts=(0, 1, 0))
        self.assertFalse(self.rules(sim=sim)["pass"])
        write_sim(sim, counts=(4, 4, 4, 4, 4, 4))  # mean above 3: the margin must rise first
        self.assertFalse(self.rules(sim=sim)["pass"])


class TestGates(unittest.TestCase):
    def test_gate_r(self):
        sc = {"freesurfer": {k: {"gate": {"M": {c: P.GATE_R[c][k] + 0.0015 for c in ("R", "A")}}} for k in P.TABLES}}
        self.assertTrue(P.gate_r(sc)[1])
        sc["freesurfer"]["own"]["gate"]["M"]["A"] += 0.001
        self.assertFalse(P.gate_r(sc)[1])

    def test_gate_t(self):
        sc = {"steps": {f"Rstop_s{s}": P.STOPS[s] for s in C.SEEDS}, "codes": P.ALL, "subjects": dict(P.PEOPLE),
              "stage272_stops": {str(k): v for k, v in P.STOPS.items()}}
        self.assertTrue(P.gate_t(sc)[1])
        with tempfile.TemporaryDirectory() as d:
            write_refs(d)
            self.assertTrue(P.gate_t(sc, d)[1])
            write_refs(d, stops={"42": 8000, "1": 14000, "2": 8000})
            self.assertFalse(P.gate_t(sc, d)[1])
        for bad in ({"steps": {**sc["steps"], "Rstop_s1": 14000}}, {"subjects": {"train": 1121, "heldout": 430}},
                    {"codes": P.ALL[1:]}, {"stage272_stops": None}):
            self.assertFalse(P.gate_t({**sc, **bad})[1], bad)

    def test_gate_n(self):
        self.assertFalse(P.gate_n(None)[1])
        ok = {"false_counts": [0, 1, 2, 0, 1, 3], "n95": 3, "settings": {"MARGIN": C.MARGIN, "BAR": C.BAR}}
        g, passed, n95 = P.gate_n(ok)
        self.assertTrue(passed)
        self.assertEqual(n95, 3)
        self.assertFalse(P.gate_n({**ok, "settings": {"MARGIN": 0.08, "BAR": C.BAR}})[1])
        self.assertFalse(P.gate_n({**ok, "false_counts": [4] * 6, "n95": 4})[1])

    def test_gate_s(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            p.write_text(json.dumps({"x": "nothing here 123_45"}))
            self.assertTrue(P.gate_s(p)[1])
            p.write_text(json.dumps({"x": "002_S_0295"}))
            self.assertFalse(P.gate_s(p)[1])

    def test_reading_and_words(self):
        self.assertTrue(P.reading(3, 2, "C").startswith("yes: R_stop"))
        self.assertTrue(P.reading(3, 2, "A").startswith("yes: ae512"))
        self.assertEqual(P.reading(2, 2, "C"), "none beyond noise")
        f = {"cell": C.CONTRASTIVE, "twin": 0.2}
        self.assertEqual(P.what_training_did(f), "the autoencoder's training dropped it")
        self.assertEqual(P.what_training_did({"cell": C.AUTOENCODER, "twin": 0.01}),
                         "the untrained network does not read it; the autoencoder's training put it in")
        self.assertEqual(P.what_training_did({"cell": C.BOTH, "twin": 0.2}), "")

    def test_settings_per_code(self):
        per = {lab: {"fits": 10, "gamma_high": 1.0} for lab in P.LABS["R"]}
        per[P.LABS["R"][0]] = {"fits": 30, "gamma_high": 0.0}
        got = P.settings_per_code({"per": per})
        self.assertAlmostEqual(got["R_stop"]["gamma_high"], 20 / 50)
        self.assertNotIn("ae512", got)

    def test_code_paths(self):
        codes, floors = P.code_paths("/x")
        self.assertTrue(str(codes["Rstop_s1"]).endswith("_s1_step16k.npz"))
        self.assertTrue(str(codes["Rstop_s42"]).endswith("_s42_step8k.npz"))
        self.assertTrue(str(floors["ae512_s2"]).endswith("stage175/ae96_u512_s2/untrained.npz"))


if __name__ == "__main__":
    unittest.main()
