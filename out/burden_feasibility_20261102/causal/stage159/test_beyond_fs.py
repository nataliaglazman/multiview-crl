"""Stage 159's toy tests (stand-in data, no ADNI and no bank): the readout from F, the content and the test find a
marker on a hidden variable and not one on F, the rank-trimmed residualizer, the verdicts, the whole table's columns,
and the rules on stand-in reports."""

import sys
import tempfile
import unittest
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import beyond_fs as B  # noqa: E402
import leftover_tests as L  # noqa: E402


def world(n=400, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((n, 6))  # the "measures"
    hidden = rng.standard_normal(n)  # what F does not measure
    code = np.column_stack([np.sin(f[:, 0]) + f[:, 1] ** 2 / 2, f[:, 2], hidden, rng.standard_normal(n) * .3])
    views = {"T1": code + .1 * rng.standard_normal(code.shape), "FLAIR": code + .1 * rng.standard_normal(code.shape)}
    return rng, f, hidden, views


class Readout(unittest.TestCase):
    def test_removes_a_function_of_f_and_keeps_the_rest(self):
        rng, f, hidden, _ = world()
        y = np.sin(f[:, 0]) + f[:, 1] ** 2 / 2 + hidden
        pred = B.predict_from(B.standardized(f), np.zeros((len(f), 0)), y, B.T.fold_list(len(f)))
        resid = y - pred
        self.assertGreater(np.corrcoef(resid, hidden)[0, 1], 0.85)
        self.assertLess(abs(np.corrcoef(resid, np.sin(f[:, 0]) + f[:, 1] ** 2 / 2)[0, 1]), 0.3)

    def test_content_and_leak(self):
        rng, f, hidden, views = world()
        fs = B.standardized(f)
        ls, beyond = B.content(views, fs, np.zeros((len(f), 0)), B.T.fold_list(len(f)))
        l = ls[B.K][0]
        self.assertGreater(abs(np.corrcoef(l[:, 0], hidden)[0, 1]), 0.8)
        self.assertTrue(all(0.2 < v < 0.8 for v in beyond.values()), beyond)
        self.assertLess(B.leak(l, fs, np.zeros((len(f), 0)), B.T.fold_list(len(f))), 0.10)


class Tests(unittest.TestCase):
    def setup(self, seed):
        rng, f, hidden, views = world(500, seed)
        fs = B.standardized(f)
        targets = {"hid": .4 * hidden + rng.standard_normal(len(f)),
                   "linF": .5 * f[:, 0] + .4 * f[:, 2] + rng.standard_normal(len(f)),
                   "curveF": .8 * np.sin(f[:, 0]) + .4 * f[:, 1] ** 2 + rng.standard_normal(len(f)),
                   "null": rng.standard_normal(len(f))}
        problem = B.Problem(fs, np.zeros((len(f), 0)), np.zeros((len(f), 0)), targets)
        ls, _ = B.content(views, fs, problem.extra, problem.folds)
        return B.cell(problem, ls[B.K][0], list(targets), spike=False, perms=500)

    def test_hidden_marker_found_and_a_linear_f_marker_not(self):
        for seed in (1, 2):
            out = self.setup(seed)
            self.assertLess(out["hid"]["q"], 0.01)
            self.assertGreater(out["linF"]["q"], 0.05)
            self.assertGreater(out["null"]["q"], 0.05)

    def test_a_curved_f_marker_leaks_but_much_less(self):
        """The limit stage 148 found: when the code and the marker share a curved function of F, the readout's
        misfit (about 16% of it at this noise and n = 500) leaks into both, and the strong base shrinks but does not
        erase it. Measured here, so the rules can quote it: the leak's partial R2 stays under .4 of a hidden marker's
        of the same size."""
        for seed in (1, 2):
            out = self.setup(seed)
            self.assertLess(out["curveF"]["partial_r2"], 0.4 * out["hid"]["partial_r2"])

    def test_trimmed_residualizer_equals_dropping_a_dummy(self):
        rng = np.random.default_rng(2)
        g = rng.integers(0, 3, 200)
        onehot = np.eye(3)[g]  # all three: dependent with the intercept
        m = rng.standard_normal((200, 4))
        a = B.residualizer(onehot)(m)
        b = B.residualizer(onehot[:, 1:])(m)
        np.testing.assert_allclose(a, b, atol=1e-10)

    def test_linear_test_is_stage_147s_on_a_full_rank_base(self):
        rng = np.random.default_rng(3)
        base, l = rng.standard_normal((150, 3)), rng.standard_normal((150, 2))
        y = l[:, 0] * .3 + rng.standard_normal(150)
        mine = B.linear_test(y, base, l, 300, np.random.default_rng(9))
        theirs = L.linear_test(y, base, l, 300, np.random.default_rng(9))
        self.assertAlmostEqual(mine["partial_r2"], theirs["partial_r2"], places=10)
        self.assertEqual(mine["p"], theirs["p"])


def rec(label, family, cells):
    return {"label": label, "family": family, "leak": 0.05, "beyond_f": {"T1": .5, "FLAIR": .5},
            "markers": {t: ({"partial_r2": r2, "q": q, "p": q, "mde": mde} if r2 is not None else None)
                        for t, (r2, q, mde) in cells.items()}}


class Verdicts(unittest.TestCase):
    M = ("a", "b", "c")

    def cells(self, hits, r2=.03, mde=.02):
        return {t: (r2 if t in hits else .005, .01 if t in hits else .5, mde) for t in self.M}

    def part_b(self, hits, mde=.02):
        return {"marginal": {t: {c: {"partial_r2": .02, "q": .01 if (t, c) in hits else .5, "mde": mde}
                                 for c in ("MT", "PV")} for t in self.M}}

    def test_p_reads_part_b(self):
        self.assertEqual(B.verdict_p(self.part_b({("a", "PV")}), self.M), ("it does", ["a"]))
        self.assertEqual(B.verdict_p(self.part_b(set()), self.M)[0], "none, to within the measured power")
        self.assertTrue(B.verdict_p(self.part_b(set(), mde=None), self.M)[0].startswith("none found, underpowered"))

    def test_h_needs_two_seeds_and_not_the_floor(self):
        c20 = [rec(f"C20_s{s}", "C20", self.cells({"a", "b"} if s != 2 else {"a"})) for s in (42, 1, 2)]
        floor = [rec(f"FLOOR_s{s}", "FLOOR", self.cells({"b"})) for s in (42, 1, 2)]
        self.assertEqual(B.verdict_h(c20, floor, self.M), ("it does", ["a"]))
        floor_all = [rec(f"FLOOR_s{s}", "FLOOR", self.cells({"a", "b"})) for s in (42, 1, 2)]
        self.assertEqual(B.verdict_h(c20, floor_all, self.M)[0], "unresolved")
        none = [rec(f"C20_s{s}", "C20", self.cells({"a"} if s == 1 else set())) for s in (42, 1, 2)]
        self.assertEqual(B.verdict_h(none, floor, self.M)[0], "it does not")

    def test_v(self):
        c = [rec("C", "C20", self.cells({"a", "b"}, .04)) for _ in range(3)]
        a0 = [rec("A", "AE20", self.cells(set(), .004)) for _ in range(3)]
        a2 = [rec("A", "AE20", self.cells({"a", "b"}, .035)) for _ in range(3)]
        none = [rec("C", "C20", self.cells(set())) for _ in range(3)]
        self.assertEqual(B.verdict_v(c, a0, self.M)[0], "contrastive-specific")
        self.assertEqual(B.verdict_v(c, a2, self.M)[0], "not specific")
        self.assertEqual(B.verdict_v(none, a0, self.M)[0], "neither")
        a1 = [rec("A", "AE20", self.cells({"a"}, .04)) for _ in range(3)]
        self.assertEqual(B.verdict_v(c, a1, self.M)[0], "partly")

    def test_g(self):
        self.assertEqual(B.verdict_g({"V": .01, "L": .02}, {"V": .3, "L": .01}), ("regional", ["L"]))
        self.assertEqual(B.verdict_g({"V": .01}, {"V": .3}), ("diffuse", []))
        self.assertEqual(B.verdict_g({"V": .3}, {"V": .3}), ("absent", []))


class Regions(unittest.TestCase):
    def test_cross_view_picks_the_shared_signal_over_larger_private_variance(self):
        rng = np.random.default_rng(6)
        n = 800
        shared = rng.standard_normal(n)
        a = rng.standard_normal((n, 20))
        b = rng.standard_normal((n, 20))
        a[:, 0] *= 4  # one large private direction per view: what top-variance picks
        b[:, 3] *= 4
        a[:, 7] += shared  # the shared signal, a small part of each view's variance
        b[:, 12] += shared
        score, corr = B.cross_view(a, b, k=1)
        # the mean of the two views' shared columns is shared + noise of variance .5: at most 1 / sqrt(1.5) = .816
        self.assertGreater(abs(np.corrcoef(score[:, 0], shared)[0, 1]), 0.7)
        top_var = np.linalg.svd(a - a.mean(0), full_matrices=False)[2][0]
        self.assertLess(abs(np.corrcoef((a - a.mean(0)) @ top_var, shared)[0, 1]), 0.3)

    def test_part_b_places_a_hidden_marker_in_its_crop(self):
        rng = np.random.default_rng(5)
        n = 500
        f = rng.standard_normal((n, 4))
        hidden = rng.standard_normal(n)
        crops = {}
        for c in ("V", "L", "T"):
            noise = rng.standard_normal((n, 6))
            x = np.column_stack([f[:, :2] @ rng.standard_normal((2, 6)) + noise])
            if c == "L":
                x[:, 0] += 2 * hidden
            crops[c] = {"T1": x + .1 * rng.standard_normal(x.shape), "FLAIR": x + .1 * rng.standard_normal(x.shape)}
        problem = B.Problem(B.standardized(f), np.zeros((n, 0)), np.zeros((n, 0)),
                            {"m": .5 * hidden + rng.standard_normal(n), "null": rng.standard_normal(n)})
        out = B.part_b(problem, B.crop_ls(problem, crops), ["m", "null"])
        self.assertEqual(out["rule_g"]["m"], {"verdict": "regional", "regions": ["L"]})
        # amendment (d): the own test runs only where the marginal test passed
        tested = {(t, c) for t, cs in out["own"].items() for c in cs}
        passed = {(t, c) for t, cs in out["marginal"].items() for c, x in cs.items() if x["q"] < B.Q}
        self.assertEqual(tested, passed)
        self.assertIn(("m", "L"), tested)


class Table(unittest.TestCase):
    def test_whole_table_keeps_columns_and_transforms(self):
        cols = [("ST1SV", "SV"), ("ST2TA", "TA"), ("ST128SV", "SV"), ("ST3CV", "CV")]
        raw = {f"s{i}": (1500.0, {"ST1SV": 100.0 + i, "ST2TA": 2.5, "ST128SV": 3.0,
                                  "ST3CV": np.nan if i < 10 else 50.0}, {}) for i in range(100)}
        names, rows = B.whole_table(raw, cols, list(raw))
        self.assertEqual(names[1:], ["ST1SV", "ST2TA", "ST128SV"])  # ST3CV is finite in 90%: dropped
        np.testing.assert_allclose(rows["s0"], [np.log(1500), np.log(100), 2.5, np.log1p(3.0)])
        # the 15:50 amendment: the line is read on the subjects given (stage 156's), so families QC blanked for
        # others do not drop the column
        names, _ = B.whole_table(raw, cols, [f"s{i}" for i in range(10, 100)])
        self.assertEqual(names[1:], ["ST1SV", "ST2TA", "ST128SV", "ST3CV"])


class Rules(unittest.TestCase):
    def test_rules_on_stand_in_reports(self):
        markers = B.MARKERS
        cells = {t: (.03 if t == "nfl" else .004, .01 if t == "nfl" else .6, .02) for t in markers}
        recs = ([rec(f"C20_s{s}", "C20", cells) for s in B.SEEDS] + [rec(f"AE20_s{s}", "AE20", cells) for s in B.SEEDS]
                + [rec(f"FLOOR_s{s}", "FLOOR", {t: (.002, .9, .03) for t in markers}) for s in B.SEEDS]
                + [rec("IMGWHOLE_s0", "IMGWHOLE", cells)])
        anat = {"rule_g": {"nfl": {"verdict": "regional", "regions": ["PV"]}},
                "marginal": {"nfl": {"PV": {"partial_r2": .02, "q": .01, "mde": .02},
                                     "V": {"partial_r2": .01, "q": .2, "mde": .02}}},
                "own": {"nfl": {"PV": {"partial_r2": .015, "q": .02}, "V": {"partial_r2": .001, "q": .8}}},
                "held": {"nfl": {"PV": {"C20_s42": .4, "AE20_s42": .3}}}}
        adni = {"stage": 159, "replicas": {"ok": True}, "facts": {"subjects": {"kept": 700}, "columns": {"kept": 300}},
                "codes": recs, "verdicts": B.verdicts(recs, anat), "part_b": {"ANAT": anat}}
        self.assertEqual(adni["verdicts"]["P"]["verdict"], "it does")
        self.assertEqual(adni["verdicts"]["H"]["verdict"], "it does")
        self.assertEqual(adni["verdicts"]["V"]["verdict"], "not specific")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "score.json"
            path.write_text(json.dumps(adni))
            text = "\n".join(B.rules(adni=path, control_path=Path(d) / "none.json", summary=Path(d) / "r.txt"))
        self.assertIn("rule P (the image beyond FreeSurfer): it does ['nfl']", text)
        self.assertIn("rule H (the contrastive code beyond FreeSurfer): it does ['nfl']", text)
        self.assertIn("rule V (contrastive against the autoencoder): not specific", text)
        self.assertIn("nfl: regional ['PV']", text)
        self.assertIn("the synthetic control", text.lower())

    def test_rules_before_anything(self):
        with tempfile.TemporaryDirectory() as d:
            text = "\n".join(B.rules(adni=Path(d) / "a.json", control_path=Path(d) / "c.json"))
        self.assertEqual(text.count("not run yet"), 2)


if __name__ == "__main__":
    unittest.main()
