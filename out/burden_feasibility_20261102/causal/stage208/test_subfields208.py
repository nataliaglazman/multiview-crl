"""Tests for stage 208's subfields208.py. Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage208:\
out/burden_feasibility_20261102/causal/stage187:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
python -m unittest out/burden_feasibility_20261102/causal/stage208/test_subfields208.py
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import subfields208 as S  # noqa: E402

assert Path(S.__file__).resolve().parent == HERE


def fake_reps(n_tr=40, n_he=20, seed=0):
    rng = np.random.default_rng(seed)
    reps = {}
    for g in ("C2", "C1"):
        for s in S.SEEDS:
            reps[f"{g}_s{s}"] = ("code", 20, None, rng.normal(size=(2, n_tr, 20)), rng.normal(size=(2, n_he, 20)))
    return reps


class Joint(unittest.TestCase):
    def test_joint_and_its_shuffle(self):
        reps = fake_reps()
        j, jx = S.joint(reps, 1), S.joint(reps, 1, shuffle=True)
        self.assertEqual(j[3].shape, (2, 40, 80))
        np.testing.assert_array_equal(j[3][..., :60], jx[3][..., :60])  # the 2 mm codes untouched
        np.testing.assert_array_equal(j[3][..., 60:], reps["C1_s1"][3])
        rows = lambda r: np.concatenate([r[3][..., 60:], r[4][..., 60:]], axis=1)  # noqa: E731
        a, b = rows(j), rows(jx)
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(np.sort(a[0, :, 0]), np.sort(b[0, :, 0]))  # the same rows, reordered
        order = [np.where(a[0, :, 0] == x)[0][0] for x in b[0, :, 0]]
        np.testing.assert_array_equal(a[1, order], b[1])  # one permutation for both views

    def test_add_joints(self):
        reps = S.add_joints(fake_reps())
        self.assertEqual({k for k in reps if k.startswith("J")}, {f"J{x}_s{s}" for x in ("", "x") for s in S.SEEDS})


def fake_reads(values, b=50, k=14):
    """r2 and boot dicts where each label's R2 is a constant per target."""
    r2, boot = {}, {}
    for lab, val in values.items():
        for v in S.VIEWS:
            r2.setdefault(lab, {})[v] = {"kernel": np.full(k, val)}
            boot[(lab, v)] = np.full((b, k), val)
    return r2, boot


class Statistics(unittest.TestCase):
    def test_m_delta_p_and_d(self):
        vals = {f"C2_s{s}": 0.04 for s in S.SEEDS} | {f"C1_s{s}": 0.06 for s in S.SEEDS} | \
               {f"A2_s{s}": 0.03 for s in S.SEEDS} | {f"A1_s{s}": 0.05 for s in S.SEEDS} | \
               {f"J_s{s}": 0.08 for s in S.SEEDS} | {f"Jx_s{s}": 0.05 for s in S.SEEDS}
        r2, boot = fake_reads(vals)
        st = S.statistics(r2, boot, np.arange(14))
        self.assertAlmostEqual(st["M"]["C1"]["point"], 0.06)
        self.assertAlmostEqual(st["delta_F"]["point"], 0.02)
        self.assertAlmostEqual(st["P"]["point"], 0.03)
        self.assertAlmostEqual(st["D"]["2mm"]["point"], 0.01)
        self.assertEqual(set(st["M_seed"]["C2"]), {f"C2_s{s}" for s in S.SEEDS})

    def test_verdicts_and_reading(self):
        hi = {"point": .02, "lo": .01, "hi": .03}
        self.assertEqual(S.verdict_f(hi, [.06, .07, .08], [.03, .04, .05], .01), "1 mm reads more")
        self.assertEqual(S.verdict_f(hi, [.06, .04, .08], [.03, .045, .05], .01), "unresolved")
        self.assertEqual(S.verdict_f({"point": -.02, "lo": -.03, "hi": -.01}, [.01] * 3, [.05] * 3, .01),
                         "1 mm reads less")
        self.assertEqual(S.verdict_f({"point": .005, "lo": -.01, "hi": .02}, [0] * 3, [0] * 3, .01),
                         "no difference beyond noise")
        self.assertEqual(S.verdict_p(hi, .01), "carries")
        self.assertEqual(S.verdict_p({"point": .02, "lo": -.01, "hi": .05}, .01), "unresolved")
        self.assertEqual(S.verdict_p({"point": .005, "lo": -.01, "hi": .02}, .01), "does not")
        self.assertEqual(S.reading("1 mm reads more", "carries"), "the 1 mm-only content is finer MTL anatomy")
        self.assertEqual(S.reading("no difference beyond noise", "does not"), "not this anatomy")
        self.assertEqual(S.reading("unresolved", "unresolved"), "described as it comes")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ashs_row(subject, day, qc=(3, 3), vol=500.0, image=""):
    r = {"PTID": subject, "EXAMDATE": f"2020-01-{day:02d}", "IMAGEUID_T1": image, "ICV": 1.4e6,
         "T2_QC_L": qc[0], "T2_QC_R": qc[1]}
    r.update({f"{c}_VOL": vol for c in S.SUBFIELDS})
    return r


class Matching(unittest.TestCase):
    def test_ashs(self):
        scans = {"a": ("2020-01-10_10_00_00.0", 111), "b": ("2020-01-10", None), "c": ("2020-01-10", None),
                 "d": ("2020-01-10", None), "e": ("2021-06-01", None)}
        rows = [ashs_row("a", 9, image="111.0"), ashs_row("a", 25),           # a: nearest (day 9), on its own image
                ashs_row("b", 11, qc=(1, 3)),                                  # b: poor QC on one side
                {**ashs_row("c", 10), "LEFT_DG_VOL": ""},                     # c: a volume missing
                ashs_row("d", 30),                                             # d: 20 days off, kept
                ashs_row("e", 10), ashs_row("x", 10)]                          # e: 17 months off; x: not in the bank
        with tempfile.TemporaryDirectory() as tmp:
            write_csv(Path(tmp) / "a.csv", rows)
            out, counts, qc = S.match_ashs(Path(tmp) / "a.csv", scans)
        self.assertEqual(set(out), {"a", "d"})
        self.assertTrue(out["a"]["exact"])
        self.assertFalse(out["d"]["exact"])
        self.assertAlmostEqual(out["a"]["y"][0], np.log(500.0))
        self.assertEqual(counts["bank subjects with an ASHS row"], 5)
        self.assertEqual(counts["within the window"], 4)
        self.assertEqual(counts["with all core volumes"], 3)
        self.assertEqual(qc, {"3": 2, "1": 1})

    def test_tau(self):
        scans = {"a": ("2020-01-10", None), "b": ("2020-01-10", None), "c": ("2020-01-10", None)}
        base = {"PHC_TRACER": "FTP", "PHC_QC_IMAGE": "1", "CTX_ENTORHINAL_SUVR": 1.2, "META_TEMPORAL_SUVR": 1.3}
        rows = [{"PTID": "a", "PHC_SCANDATE": "2020-02-01", **base},
                {"PTID": "a", "PHC_SCANDATE": "2020-06-01", **base, "CTX_ENTORHINAL_SUVR": 2.0},
                {"PTID": "b", "PHC_SCANDATE": "2020-01-12", **base, "PHC_TRACER": "MK"},
                {"PTID": "c", "PHC_SCANDATE": "2020-01-12", **base, "PHC_QC_IMAGE": "0"}]
        with tempfile.TemporaryDirectory() as tmp:
            write_csv(Path(tmp) / "t.csv", rows)
            out, counts = S.match_tau(Path(tmp) / "t.csv", scans)
        self.assertEqual(set(out), {"a"})
        self.assertAlmostEqual(out["a"][0], np.log(1.2))
        self.assertEqual(counts["bank subjects with a flortaucipir scan (image QC 1)"], 1)


class Targets(unittest.TestCase):
    def test_residualize_removes_the_covariates(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(400, 5))
        own = rng.normal(size=(400, 2))
        y = x @ rng.normal(size=(5, 2)) * 2 + own
        res = S.residualize(y, x, S_folds(400))
        self.assertLess(np.abs(np.corrcoef(np.hstack([res, x]).T)[:2, 2:]).max(), 0.15)
        self.assertGreater(np.corrcoef(res[:, 0], own[:, 0])[0, 1], 0.9)

    def test_rows_of(self):
        tr, he, order = S.rows_of(["c", "a", "z", "q"], ["a", "b", "c"], ["p", "q"])
        self.assertEqual(tr.tolist(), [0, 2])
        self.assertEqual(he.tolist(), [1])
        self.assertEqual(order, ["a", "c", "q"])


def S_folds(n):
    import code_to_code as T

    return T.fold_list(n)


def write_exports(root, n_tr=150, n_he=70, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array([f"{i % 900:03d}_S_{2000 + i}" for i in range(n_tr + n_he)])
    c = rng.normal(size=(n_tr + n_he, 5))
    for g, pattern in S.GROUPS.items():
        for s in S.SEEDS:
            path = Path(root) / pattern.format(s)
            path.parent.mkdir(parents=True, exist_ok=True)
            z = np.stack([np.tanh(c @ rng.normal(size=(5, 20))) + 0.3 * rng.normal(size=(n_tr + n_he, 20))
                          for _ in S.VIEWS])
            np.savez(path, ids_train=ids[:n_tr], ids_val=ids[n_tr:n_tr + 40], ids_test=ids[n_tr + 40:],
                     code_train=z[:, :n_tr], code_val=z[:, n_tr:n_tr + 40], code_test=z[:, n_tr + 40:])
    return ids, c


class Score(unittest.TestCase):
    def test_score_end_to_end_writes_aggregates_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids, c = write_exports(tmp)
            rng = np.random.default_rng(1)
            tables = Path(tmp) / "tables"
            tables.mkdir()
            scans = {s: ("2020-01-10", None) for s in ids}
            rows = []
            for i, s in enumerate(ids[:200]):
                r = ashs_row(s, 10)
                r.update({f"{k}_VOL": float(np.exp(6 + 0.1 * c[i, j % 5] + 0.05 * rng.normal()))
                          for j, k in enumerate(S.SUBFIELDS)})
                rows.append(r)
            write_csv(tables / S.ASHS_FILE, rows)
            write_csv(tables / S.TAU_FILE, [{"PTID": s, "PHC_SCANDATE": "2020-01-20", "PHC_TRACER": "FTP",
                                             "PHC_QC_IMAGE": "1", "CTX_ENTORHINAL_SUVR": float(np.exp(0.2 + 0.1 * c[i, 0])),
                                             "META_TEMPORAL_SUVR": 1.2} for i, s in enumerate(ids[:150])])
            table = {s: rng.normal(size=6) for s in ids}
            acq = {s: np.eye(3)[i % 3] for i, s in enumerate(ids)}
            out = Path(tmp) / "score.json"
            args = type("A", (), {"adni": tmp, "tables": str(tables), "anchors": "a", "freesurfer": "f",
                                  "manifest": "m"})()
            with patch.object(S, "bank_scans", return_value=scans), \
                    patch.object(S, "covariates", return_value=(table, acq)), patch.object(S, "MIN_SUBJECTS", 100):
                S.score(out, args)
            text = out.read_text()
            self.assertFalse(any(s in text for s in ids))
            sc = json.loads(text)
            self.assertEqual(sc["subjects"]["subfields (ASHS, table, acquisition)"], 200)
            self.assertEqual(set(sc["subfields"]), set(S.FORMS))
            whole = sc["subfields"]["whole"]
            self.assertGreater(whole["M"]["C2"]["point"], 0.2)  # the planted subfields are read
            self.assertIn("P", sc["subfields"]["beyond"])
            self.assertIn("tau", sc)
            self.assertEqual(set(sc["left_right"]["beyond"]), set(S.CORE))

    def test_gate_s(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids, _ = write_exports(tmp)
            tables = Path(tmp) / "tables"
            tables.mkdir()
            write_csv(tables / S.ASHS_FILE, [ashs_row(s, 10) for s in ids[:30]])
            write_csv(tables / S.TAU_FILE, [{"PTID": "x", "PHC_SCANDATE": "2020-01-20", "PHC_TRACER": "FTP",
                                             "PHC_QC_IMAGE": "1", "CTX_ENTORHINAL_SUVR": 1, "META_TEMPORAL_SUVR": 1}])
            args = type("A", (), {"adni": tmp, "tables": str(tables), "anchors": "a", "freesurfer": "f",
                                  "manifest": "m"})()
            with patch.object(S, "bank_scans", return_value={s: ("2020-01-10", None) for s in ids}), \
                    patch.object(S, "covariates", return_value=({s: np.zeros(3) for s in ids},
                                                                {s: np.zeros(2) for s in ids})):
                with self.assertRaises(SystemExit) as e:
                    S.score(Path(tmp) / "score.json", args)
            self.assertIn("gate S", str(e.exception))
            self.assertFalse(json.loads((Path(tmp) / "score.json").read_text())["gate_S"])


class Simulation(unittest.TestCase):
    def test_planted_1mm_content_is_found(self):
        with patch.object(S, "SIM_N", 400), patch.object(S, "SIM_TRAIN", 280):
            null = S.sim_run(5, 0.0, 0.17)
            planted = S.sim_run(5, 0.30, 0.17)
        self.assertGreater(planted["P"]["point"], null["P"]["point"] + 0.05)
        self.assertGreater(planted["delta_F"]["point"], null["delta_F"]["point"] + 0.05)

    def test_level_for(self):
        sim = {"levels": [{"signal": s, "null_M": {"C2": m}} for s, m in ((.075, .017), (.115, .047), (.17, .09))]}
        self.assertEqual(S.level_for(sim, 0.03)["signal"], 0.075)
        self.assertEqual(S.level_for(sim, 0.07)["signal"], 0.17)


class Rules(unittest.TestCase):
    def test_rules_read_with_the_nearest_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = lambda f, p: {"M": {"C2": .05, "C1": .05}, "M_seed": {"C1": {"a": .06, "b": .07, "c": .08},  # noqa
                                                                         "C2": {"a": .03, "b": .04, "c": .05}},
                                "delta_F": {"point": f, "lo": f - .002, "hi": f + .002},
                                "P": {"point": p, "lo": p - .002, "hi": p + .002}, "power": 0.0}
            levels = []
            for sig, mc2 in ((.075, .017), (.115, .047), (.17, .09)):
                null = [row(0.001 * (i % 10), 0.001 * (i % 10)) for i in range(60)]
                power = [{**row(.05, .05), "power": p} for p in S.POWER for _ in range(20)]
                lv = {"signal": sig, "null": null, "power": power, "null_M": {"C2": mc2, "C1": mc2}}
                lv["margins"] = S.margins(null)
                lv["power_summary"] = S.power_summary(lv)
                levels.append(lv)
            (Path(tmp) / "sim.json").write_text(json.dumps({"n": 900, "levels": levels}))
            blk = {"M": {g: {"point": .045, "lo": .03, "hi": .06} for g in ("C2", "C1", "A2", "A1")},
                   "M_seed": {"C1": {"a": .06, "b": .07, "c": .08}, "C2": {"a": .03, "b": .04, "c": .05}},
                   "delta_F": {"point": .03, "lo": .01, "hi": .05}, "P": {"point": .02, "lo": .01, "hi": .03},
                   "P_seed": {"42": .02, "1": .02, "2": .02},
                   "D": {r: {"point": 0, "lo": -.01, "hi": .01} for r in ("2mm", "1mm")},
                   "per_target": {"C2": [0.0] * 14}, "heldout_M": {"C2": .04}}
            sc = {"subjects": {"subfields (ASHS, table, acquisition)": 900}, "gate_S": True,
                  "subfields": {f: blk for f in S.FORMS}, "left_right": {f: {c: .3 for c in S.CORE} for f in S.FORMS}}
            (Path(tmp) / "score.json").write_text(json.dumps(sc))
            out = S.rules(str(Path(tmp) / "score.json"), str(Path(tmp) / "sim.json"), str(Path(tmp) / "rules.txt"))
            self.assertEqual(out["verdict_F"], "1 mm reads more")
            self.assertEqual(out["verdict_P"], "carries")
            self.assertIn("margins from level 0.115", (Path(tmp) / "rules.txt").read_text())


if __name__ == "__main__":
    unittest.main()
