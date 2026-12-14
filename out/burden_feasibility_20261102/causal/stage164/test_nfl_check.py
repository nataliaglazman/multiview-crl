"""Stage 164's toy tests (stand-in data, no ADNI and no bank): the sets (spline, cells, medians, components), that the
removal with no set is stage 159's exactly, that a set in the base takes a link it carries, rules E and N, the kernel
R2, the plasma timing and the summary on stand-in reports."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import beyond_fs as B  # noqa: E402
import nfl_check as C  # noqa: E402


class Sets(unittest.TestCase):
    def test_spline_is_linear_beyond_the_outer_knots(self):
        x = np.linspace(-3, 3, 601)
        s = C.spline(x)
        self.assertEqual(s.shape, (601, 4))
        np.testing.assert_allclose(s[:, 0], x)
        t = np.percentile(x, C.KNOTS)
        for j in range(1, 4):
            for side in (x < t[0], x > t[-1]):
                second = np.diff(s[side, j], 2)
                self.assertLess(np.abs(second).max(), 1e-9)
            self.assertGreater(np.abs(np.diff(s[(x > t[1]) & (x < t[3]), j], 2)).max(), 1e-9)

    def test_age_set(self):
        rng = np.random.default_rng(0)
        extra = np.column_stack([rng.standard_normal(200), rng.integers(2, size=200), rng.integers(3, size=200)])
        self.assertEqual(C.age_set(extra).shape, (200, 9))

    def test_cells_fall_back_when_rare(self):
        labels = {"site": ["a"] * 10 + ["b"] * 5 + ["c"] * 9, "phase": ["1"] * 10 + ["1"] * 5 + ["2"] * 9,
                  "t1_protocol": ["p"] * 24, "flair_protocol": ["q"] * 20 + ["r"] * 4,
                  "field_strength": ["3"] * 24}
        x, counts = C.cell_set(labels)
        self.assertEqual(counts["site x phase"], {"cells": 3, "kept": 2, "subjects_in_kept": 19})
        self.assertEqual(counts["T1 x FLAIR protocol"]["kept"], 1)
        self.assertEqual(counts["field x phase"]["kept"], 2)
        self.assertEqual(x.shape, (24, 5))
        self.assertTrue((x[10:15, :2] == 0).all())  # site b's 5 subjects: no cell column of their own

    def test_filled(self):
        x, n = C.filled([[1.0, np.nan], [3.0, 4.0], [np.nan, 6.0]])
        self.assertEqual(n, 2)
        np.testing.assert_allclose(x, [[1, 5], [3, 4], [2, 6]])

    def test_components(self):
        rng = np.random.default_rng(1)
        z = rng.standard_normal((300, 3)) @ rng.standard_normal((3, 30))
        pcs = C.components(z)
        self.assertEqual(pcs.shape, (300, 3))  # rank 3
        np.testing.assert_allclose(pcs.std(0), 1, atol=1e-9)
        z2 = rng.standard_normal((300, 40))
        self.assertEqual(C.components(z2).shape[1], 10)
        perm = rng.permutation(300)
        np.testing.assert_allclose(np.abs(C.components(z2[perm])), np.abs(C.components(z2)[perm]), atol=1e-8)
        sets = C.make_sets({"ACQX": z2, "QC": z, "AGE": rng.standard_normal((300, 9))})
        self.assertEqual(sets["ALL"][0].shape, (300, 40 + 30 + 9))
        self.assertEqual(sets["ALL"][1].shape, (300, 10 + 3 + 9))


def world(n=400, seed=0, link="cell"):
    """A small problem: F, acquisition, a target on most rows; code and target share a cell effect or a hidden
    variable."""
    rng = np.random.default_rng(seed)
    site, phase = rng.integers(8, size=n), rng.integers(2, size=n)
    acq = np.column_stack([(site[:, None] == np.arange(8)), (phase[:, None] == np.arange(2))]).astype(float)
    cell = rng.standard_normal((8, 2))[site, phase]
    hidden = rng.standard_normal(n)
    f = rng.standard_normal((n, 6))
    extra = B.standardized(np.column_stack([rng.standard_normal(n), rng.integers(2, size=n), rng.integers(3, size=n)]))
    shared = cell if link == "cell" else hidden
    code = np.column_stack([f[:, 0], f[:, 1] ** 2, shared, rng.standard_normal(n) * .3])
    views = {v: code + .1 * rng.standard_normal(code.shape) for v in B.VIEWS}
    y = f[:, 0] + .8 * shared + rng.standard_normal(n)
    rows = np.sort(rng.choice(n, 300, replace=False))
    target = np.full(n, np.nan)
    target[rows] = y[rows]
    problem = B.Problem(B.standardized(f), extra, acq, {C.TARGET: target})
    labels = {"site": site.astype(str), "phase": phase.astype(str), "field_strength": ["3"] * n,
              "t1_protocol": ["p"] * n, "flair_protocol": ["q"] * n}
    return problem, views, labels, target, rows


class Removal(unittest.TestCase):
    def test_no_set_is_stage_159(self):
        problem, views, _, y, rows = world()
        ls, beyond = B.content(views, problem.fs, problem.extra, problem.folds)
        theirs = B.linear_test(y[rows], problem.base(C.TARGET), ls[B.K][0][rows], 200,
                               np.random.default_rng(C.SEED))
        rem = C.Removal(problem)
        mine_ls, mine_beyond = rem.ls(views)
        np.testing.assert_array_equal(mine_ls[B.K], ls[B.K][0])
        self.assertEqual(mine_beyond, beyond)
        np.testing.assert_array_equal(rem.base(y[rows], rows), problem.base(C.TARGET))
        mine = C.test(y[rows], rem.base(y[rows], rows), mine_ls[B.K][rows], 200)
        self.assertEqual(mine["partial_r2"], theirs["partial_r2"])
        self.assertEqual(mine["p"], theirs["p"])
        self.assertAlmostEqual(C.partial_r2(y[rows], rem.base(y[rows], rows), mine_ls[B.K][rows]),
                               theirs["partial_r2"], places=12)

    def test_a_set_takes_the_link_it_carries(self):
        for link, gone in (("cell", True), ("hidden", False)):
            problem, views, labels, y, rows = world(link=link)
            z = C.cell_set(labels, min_cell=8)[0]
            pcs = C.components(z)
            none = C.partial_r2(y[rows], C.Removal(problem).base(y[rows], rows),
                                C.Removal(problem).ls(views)[0][B.K][rows])
            rem = C.Removal(problem, z, pcs)
            with_z = C.partial_r2(y[rows], rem.base(y[rows], rows), rem.ls(views)[0][B.K][rows])
            self.assertGreater(none, .05, link)
            if gone:
                self.assertLess(with_z / none, .3, link)
            else:
                self.assertGreater(with_z / none, .75, link)


class Rules(unittest.TestCase):
    def test_rule_e(self):
        none = [.06, .06, .06]
        shuffled = [[.058, .06, .062]] * 20
        self.assertEqual(C.rule_e(none, [.01, .02, .015], [.3, .04, .2], shuffled)["verdict"], "explains")
        self.assertEqual(C.rule_e(none, [.01, .02, .015], [.01, .04, .2], shuffled)["verdict"], "partly")
        low = [[.01, .02, .015]] + shuffled[1:]
        self.assertEqual(C.rule_e(none, [.01, .02, .015], [.3, .4, .2], low)["verdict"], "partly")
        self.assertEqual(C.rule_e(none, [.05, .055, .06], [.01, .02, .2], shuffled)["verdict"], "does not explain")
        self.assertEqual(C.rule_e(none, [.04, .04, .04], [.01, .02, .2], shuffled)["verdict"], "partly")
        e = C.rule_e(none, [.03, .03, .03], [.1, .1, .1], shuffled)
        self.assertAlmostEqual(e["ratio"], .5)
        self.assertEqual(e["verdict"], "explains")

    def test_rule_n(self):
        def e(**v):
            return {s: {"verdict": v.get(s, "partly")} for s in C.SETS}

        x, d = "explains", "does not explain"
        self.assertEqual(C.rule_n(e(ACQX=x, AGE=d)), "scanner")
        self.assertEqual(C.rule_n(e(QC=x, AGE=d)), "scanner (scan quality, or what the scan statistics carry)")
        self.assertEqual(C.rule_n(e(AGE=x)), "age")
        self.assertEqual(C.rule_n(e(AGE=x, ACQX=x)), "both")
        self.assertEqual(C.rule_n(e(ALL=x)), "jointly")
        self.assertEqual(C.rule_n(e(ACQX=d, QC=d, AGE=d, ALL=d)), "neither, as measured")
        self.assertEqual(C.rule_n(e()), "unresolved")


class Described(unittest.TestCase):
    def test_kernel_r2(self):
        rng = np.random.default_rng(2)
        x = rng.uniform(-2, 2, (300, 2))
        self.assertGreater(C.kernel_r2(x, np.sin(2 * x[:, 0]) + .1 * rng.standard_normal(300), B.T.fold_list(300)),
                           .8)
        self.assertLess(C.kernel_r2(x, rng.standard_normal(300), B.T.fold_list(300)), .05)

    def test_rank_normal(self):
        r = C.rank_normal(np.array([5.0, 1.0, 3.0, 100.0]))
        self.assertEqual(list(np.argsort(r)), [1, 2, 0, 3])
        self.assertAlmostEqual(r.mean(), 0.0)

    def test_plasma_timing(self):
        import datetime as dt

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plasma.csv"
            path.write_text('"PHASE","PTID","EXAMDATE","pT217_F","AB42_AB40_F","NfL_Q","GFAP_Q"\n'
                            '"ADNI3","S1","2020-01-11","1","0.1","10","100"\n'
                            '"ADNI3","S1","2020-03-01","1","0.1","10","100"\n'
                            '"ADNI4","S2","2021-06-01","1","0.1","-1","100"\n'
                            '"ADNI4","S2","2021-06-05","1","0.1","12","100"\n')
            main = {"S1": (dt.date(2020, 1, 1), "train"), "S2": (dt.date(2021, 6, 1), "test")}
            info = {"S1": {"phase": "ADNI3"}, "S2": {"phase": "ADNI3"}}
            out = C.plasma_timing(path, main, ["S1", "S2"], np.array([0, 1]), info)
        self.assertEqual(out["n"], 2)
        self.assertEqual(out["days"]["max"], 10.0)
        self.assertEqual(out["phases"], {"plasma ADNI3 / MRI ADNI3": 1, "plasma ADNI4 / MRI ADNI3": 1})


def stand_in():
    sets = {s: {"verdict": v, "ratio": r, "shuffled": {"min": .8, "median": 1.0, "all": [1.0]},
                "partial_r2": [.02] * 3, "p": [.2] * 3, "hits": 0}
            for s, v, r in (("ACQX", "explains", .3), ("QC", "partly", .6), ("AGE", "does not explain", .95),
                            ("ALL", "explains", .25), ("SCAN", "partly", .7), ("POSMASK", "partly", .9))}
    cell = {"partial_r2": .05, "p": .01, "leak": -.1, "beyond_f": {"T1": .9, "FLAIR": .9}}
    labs = ["AE20_s1", "AE20_s2", "AE20_s42", "C20_s1", "FLOOR_s1", "AE96_s0"]
    cells = {s: {lab: dict(cell) for lab in labs} for s in ("none",) + C.SETS + C.PARTS}
    t = {"partial_r2": .05, "p": .01}
    return {"stage": 164, "replicas": {"ok": True, "facts": {"kept": 792}, "nfl_ok": True},
            "sets": {"acqx_columns": 40, "acqx_cells": {}, "medians_set": {}},
            "core": {"none": {"partial_r2": [.057] * 3, "p": [.002] * 3}, "sets": sets, "rule_n": "scanner"},
            "cells": cells,
            "described": {"view_split": {"none": "FLAIR", "ALL": "neither alone", "cells": {"none|AE20_s1|T1": t}},
                          "ranks": {"none|AE20_s1": t}, "stratum": {"stratum": "ADNI3|3.0", "n": 200,
                                                                     "cells": {"AE20_s1": t}},
                          "K": {"none|AE20_s1|K=3": t}, "mde": {"none|AE20_s1": .05},
                          "directions": {"AE20_s1": [{"partial_r2": .03, "from": {"ACQX": .1, "QC": .2, "AGE": 0}}]},
                          "plasma_timing": {"n": 389, "days": {"median": 10, "q1": 3, "q3": 30, "max": 90},
                                            "phases": {"plasma ADNI3 / MRI ADNI3": 389}}}}


class Summary(unittest.TestCase):
    def test_rules_on_stand_in_reports(self):
        control = {"control": {"passes": True, "checks": {"cell: ...": True},
                               "verdicts": {c: {s: {"explains": 10} for s in C.SETS} for c in ("cell", "age", "real")}}}
        with tempfile.TemporaryDirectory() as d:
            a, c = Path(d) / "score.json", Path(d) / "control.json"
            a.write_text(json.dumps(stand_in()))
            c.write_text(json.dumps(control))
            text = "\n".join(C.rules(adni=a, control_path=c, summary=Path(d) / "r.txt"))
            self.assertTrue((Path(d) / "r.txt").exists())
        self.assertIn("S164 (10 draws per case): PASSES", text)
        self.assertIn("ACQX: EXPLAINS  r 0.30", text)
        self.assertIn("rule N: SCANNER", text)
        self.assertIn("view split: FLAIR (with ALL: neither alone)", text)

    def test_rules_before_anything(self):
        with tempfile.TemporaryDirectory() as d:
            text = "\n".join(C.rules(adni=Path(d) / "a.json", control_path=Path(d) / "c.json"))
        self.assertEqual(text.count("not run yet"), 2)

    def test_stopped(self):
        s = {"stage": 164, "replicas": {"ok": False}, "stopped": "a replica fails: nothing is read"}
        self.assertIn("STOPPED", "\n".join(C.adni_lines(s)))

    def test_unresolved_reads_as_declared(self):
        s = stand_in()
        s["core"]["rule_n"] = "unresolved"
        self.assertIn("rule N: UNRESOLVED (declared 11 Dec: no set takes the link", "\n".join(C.adni_lines(s)))


def record(case, draw, verdicts, found=True):
    return {"case": case, "draw": draw, "none": {"partial_r2": [.06] * 3, "p": [.01] * 3, "found": found},
            "sets": {s: {"verdict": verdicts.get(s, "partly"), "ratio": 1.0, "hits": 3, "shuffled_min": .5}
                     for s in C.SETS},
            "rule_n": "unresolved"}


class ControlAmendment(unittest.TestCase):
    """Option (b), 11 Dec: the real case passes if no set explains it in >= 8 of 10, and only it reruns."""

    x = "explains"

    def planted(self):
        return ([record("cell", k, {"ACQX": self.x}) for k in range(10)]
                + [record("age", k, {"AGE": self.x}) for k in range(10)])

    def stored(self, d, syn=None, cases=("cell", "age", "real")):
        recs = [r for r in self.planted() if r["case"] in cases]
        recs += [record("real", k, {}, found=False) for k in range(10)] if "real" in cases else []
        path = Path(d) / "control.json"
        path.write_text(json.dumps({"stage": 164, "syn": syn or dict(C.SYN, y_real=.20), "draws": recs}))
        return path

    def test_real_check_is_no_set_explains(self):
        real = [record("real", k, {}) for k in range(8)] + [record("real", k, {"QC": self.x}) for k in (8, 9)]
        v = C.control_verdict(self.planted() + real)
        self.assertTrue(v["passes"])
        self.assertIn("real: no set explains it in >= 8", v["checks"])
        self.assertEqual(v["right"]["real"], 0)  # the check as first written: every set 'does not explain' in none
        real[0] = record("real", 0, {"ALL": self.x})
        self.assertFalse(C.control_verdict(self.planted() + real)["passes"])
        lost = [record("real", k, {}, found=k > 2) for k in range(10)]
        self.assertFalse(C.control_verdict(self.planted() + lost)["passes"])

    def test_control_real_reruns_only_the_real_case(self):
        calls = []

        def task(case, draw):
            calls.append((case, draw))
            return record(case, draw, {})

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "control_b.json"
            rep = C.control_real(out, self.stored(d), 1, task=task)
            saved = json.loads(out.read_text())
        self.assertEqual(calls, [("real", k) for k in range(10)])
        self.assertEqual(len(rep["draws"]), 30)
        self.assertTrue(all(r["none"]["found"] for r in rep["draws"] if r["case"] == "real"))
        self.assertTrue(rep["control"]["passes"])
        self.assertEqual(saved["amended"]["y_real_before"], .20)
        self.assertEqual(saved["syn"]["y_real"], C.SYN["y_real"])
        text = "\n".join(C.control_lines(saved))
        self.assertIn("amended 11 Dec 2026, option (b): the real case rerun at y_real 0.26 (was 0.2)", text)
        self.assertIn("[x] real: no set explains it in >= 8", text)
        self.assertIn("as first written): every set 'does not explain' in 0 of 10", text)

    def test_control_real_refuses_other_stored_draws(self):
        task = lambda case, draw: record(case, draw, {})  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                C.control_real(Path(d) / "b.json", self.stored(d, syn=dict(C.SYN, sites=20)), 1, task=task)
            with self.assertRaises(SystemExit):
                C.control_real(Path(d) / "b.json", self.stored(d, cases=("cell", "real")), 1, task=task)

    def test_y_real_moves_only_the_real_case(self):
        """Why the stored cell and age draws stand: the link enters only the real case's target."""
        for case in ("cell", "age", "real"):
            a = C.toy(case, 3, dict(C.SYN, y_real=.20))
            b = C.toy(case, 3, dict(C.SYN, y_real=.26))
            for lab in a[1]:
                for v in a[1][lab]:
                    np.testing.assert_array_equal(a[1][lab][v], b[1][lab][v])
            np.testing.assert_array_equal(a[4], b[4])
            same = np.array_equal(a[3][a[4]], b[3][b[4]])
            self.assertEqual(same, case != "real", case)


if __name__ == "__main__":
    unittest.main()
