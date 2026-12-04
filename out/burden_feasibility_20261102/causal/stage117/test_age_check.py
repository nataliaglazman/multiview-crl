"""Tests for stage 117's age_check.py (synthetic data only; causal-learn as installed on the PC).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage117/test_age_check.py
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "stage115"))  # power_check (check S14's generator)
sys.path.insert(0, str(HERE.parents[0] / "stage112"))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))  # this stage's copies of stage 115's modules come first
import age_check as S  # noqa: E402
import block_graph as B  # noqa: E402
import power_check as PW  # noqa: E402

NFL = S.G.TABULAR.index("nfl")


def r2(y, x):
    xx = np.column_stack([np.ones(len(y)), x])
    resid = y - xx @ np.linalg.lstsq(xx, y, rcond=None)[0]
    return 1 - resid.var() / y.var()


class Tests(unittest.TestCase):
    def test_copies_are_stage_115s(self):
        self.assertTrue(B.__file__.startswith(str(HERE)))
        self.assertTrue(S.G.__file__.startswith(str(HERE)))

    def test_spline_basis(self):
        x = np.random.default_rng(0).normal(size=600)
        basis = S.rcs(x)
        self.assertEqual(basis.shape, (600, 4))
        np.testing.assert_allclose(basis.mean(0), 0, atol=1e-12)
        np.testing.assert_allclose(basis.std(0), 1, atol=1e-12)
        self.assertAlmostEqual(np.corrcoef(basis[:, 0], x)[0, 1], 1.0, places=12)
        self.assertGreater(r2(x ** 2, basis), 0.95)  # what one column of age cannot hold
        self.assertLess(r2(x ** 2, x), 0.05)
        self.assertGreater(r2(np.exp(x), basis), 0.9)  # linear in the tails by design, so not all of exp
        self.assertGreater(r2(np.exp(x), basis), r2(np.exp(x), x) + 0.3)
        head, tail = x < np.quantile(x, 0.05), x > np.quantile(x, 0.95)
        for j in range(1, 4):  # restricted: flat below the first knot, linear beyond the last
            self.assertLess(np.ptp(basis[head, j]), 1e-10)
            fit = np.polyfit(x[tail], basis[tail, j], 1)
            self.assertLess(np.abs(basis[tail, j] - np.polyval(fit, x[tail])).max(), 1e-8)

    def test_linear_guards_rank(self):
        rng = np.random.default_rng(1)
        n = 456
        a, b, z = rng.normal(size=(n, 3)), rng.normal(size=(n, 1)), rng.normal(size=(n, 2))
        self.assertEqual(S.linear_p(np.full((n, 1), 5.0), b, z), 1.0)
        self.assertEqual(S.linear_p(z[:, :1] * 2 + 1, b, z), 1.0)
        repeated = np.column_stack([a, a[:, :1], a[:, 1] - a[:, 2]])
        self.assertAlmostEqual(S.linear_p(repeated, b, z), S.linear_p(a, b, z), places=10)

    def test_linear_is_115bs_on_full_rank_blocks(self):
        rng = np.random.default_rng(2)
        n = 456
        for p, q, r in ((14, 1, 4), (4, 14, 6), (1, 1, 0)):
            x, z = rng.normal(size=(n, p)), rng.normal(size=(n, max(r, 1)))
            y = 0.1 * x[:, :1] + rng.normal(size=(n, q))
            zz = z if r else None
            self.assertAlmostEqual(math.log10(S.linear_p(x, y, zz)), math.log10(B.linear_p(x, y, zz)), places=9)

    def test_replica_is_115bs_graph(self):
        for d in range(3):
            z = PW.generate(0.2, 1.0, d)
            np.testing.assert_array_equal(S.discover(z, "single"), B.discover(z, 0.01, "knowledge", "linear")[0])
        sub = z[B.subsample(len(z), 7)]
        np.testing.assert_array_equal(S.discover(sub, "single"), B.discover(sub, 0.01, "knowledge", "linear")[0])

    def test_spline_removes_the_age_artefact_and_keeps_real_links(self):
        # check S14's generator: NfL = exp(kappa age), the image's age latent quadratic in age; gamma: a real link
        def f(gamma, kappa, mode, draws=10):
            return np.mean([S.discover(PW.generate(gamma, kappa, d), mode)[NFL, S.IMAGE] != 0 for d in range(draws)])

        self.assertGreaterEqual(f(0.0, 1.5, "single"), 0.3)  # the artefact, with age as one column
        self.assertLessEqual(f(0.0, 1.5, "spline"), 0.1)
        self.assertGreaterEqual(f(0.3, 0.0, "spline"), 0.8)  # a real link survives the spline

    def test_knowledge_holds_with_an_age_block(self):
        z = PW.generate(0.2, 1.0, 0)
        g = S.discover(z, "spline")
        for a in ("age", "male", "apoe4"):
            i = S.NODES.index(a)
            for v in range(len(S.NODES)):
                self.assertFalse(g[i, v] == 1 and g[v, i] == -1, f"arrow into {a}")

    def test_marker_tests(self):
        rng = np.random.default_rng(3)
        n = 500
        tab = rng.normal(size=(n, 9))
        tab[:, 1] = rng.random(n) < 0.5
        age = tab[:, 0]
        image = np.column_stack([age ** 2 + 0.5 * rng.normal(size=n) for _ in range(3)]
                                + [rng.normal(size=n) for _ in range(3)])
        tab[:, S.G.TABULAR.index("ptau217")] = np.exp(age) + 0.5 * rng.normal(size=n)  # through age only
        tab[:, S.G.TABULAR.index("gfap")] = image[:, 4] + 0.7 * rng.normal(size=n)  # beyond age
        z = S.G.normal_scores(np.column_stack([tab, image]))
        for kind in ("kernel", "linear"):
            p = S.marker_tests(z, kind)
            self.assertLess(p["ptau217"]["marginal"], 0.01, kind)
            self.assertGreater(p["ptau217"]["age_sex"], 0.01, kind)
            self.assertLess(p["gfap"]["marginal"], 0.01, kind)
            self.assertLess(p["gfap"]["age_sex"], 0.01, kind)
            self.assertGreater(p["nfl"]["marginal"], 0.01, kind)

    def test_rules_and_read(self):
        r, ref = fake_report()
        ru = S.rules(r)
        self.assertEqual(ru["A1 gfap"]["verdict"], "survives")
        self.assertAlmostEqual(ru["A1 gfap"]["kept"], 0.8)
        self.assertEqual(ru["A1 nfl"]["verdict"], "age artefact")
        self.assertEqual((ru["B1 p-tau217 code"]["marginal"], ru["B1 p-tau217 code"]["age_sex"]), (3, 1))
        self.assertTrue(ru["B1 p-tau217 code"]["related"])
        self.assertFalse(ru["B1 p-tau217 code"]["beyond age and sex"])
        self.assertFalse(ru["B1 p-tau217 twin"]["related"])
        flat, _ = fake_report()
        for key in flat["A"]:
            if key.endswith("/single") and "/twin/" in key:
                flat["A"][key]["f"]["nfl"] = 0.5
        self.assertTrue(S.rules(flat)["A1 nfl"]["verdict"].startswith("not testable"))
        r["rules"] = ru
        with tempfile.TemporaryDirectory() as tmp:
            path, refpath, summary = Path(tmp, "r.json"), Path(tmp, "blocks.json"), Path(tmp, "s.txt")
            path.write_text(json.dumps(r))
            refpath.write_text(json.dumps(ref))
            self.assertEqual(S.replica(r, refpath)["largest f gap"], 0.0)
            self.assertEqual(S.replica(r, refpath)["full-sample image edges equal"], 16)
            S.read(path, summary, refpath)
            text = summary.read_text()
            self.assertIn("A1 gfap: survives", text)
            self.assertIn("largest f gap 0.0, 0 keys with any gap, full-sample image edges equal in 16", text)


class Score(unittest.TestCase):
    def test_score_end_to_end(self):
        # stage 115's prepare replaced by synthetic state with the same keys; 3 subsamples, 2 workers
        def prepare(*args):
            S.G.STATE.clear()
            for subset in S.G.SUBSETS:
                for u in S.G.RULED:
                    for kind in ("code", "twin"):
                        for v, view in enumerate(("T1", "FLAIR")):
                            z = PW.generate(0.3 if kind == "code" else 0.0, 1.0, u + v, n=150, k=8)
                            S.G.STATE[f"{subset}/{u}/{kind}/{view}"] = z
            return {"all": 150, "heldout": 150}, {16: "a", 20: "b"}, {16: {"code": 8}, 20: {"code": 8}}, {}

        real = S.G.prepare
        S.G.prepare = prepare
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp, "r.json")
                r = S.score(out, *[None] * 9, jobs=2, subsamples=3)
                self.assertEqual(len(r["A"]), 32)
                self.assertEqual(len(r["B"]), 32)
                self.assertEqual(set(r["rules"]), {"A1 gfap", "A1 nfl", "B1 p-tau217 code", "B1 p-tau217 twin"})
                e = r["B"]["all/16/code/T1/kernel"]["ptau217"]["marginal"]
                self.assertTrue(0 <= e["p"] <= 1 and e["rejected"] in (0, 1 / 3, 2 / 3, 1))
                self.assertEqual(r["A"]["all/16/code/T1/single"]["f"]["age"], 1.0)
                S.read(out)
        finally:
            S.G.prepare = real


def fake_report():
    """A report shaped as score writes it, with GFAP kept by the spline, NfL lost, and p-tau217 marginal only."""
    a, b, ref = {}, {}, {}
    marg = {16: {"T1": 1e-4, "FLAIR": 1e-5}, 20: {"T1": 0.02, "FLAIR": 1e-3}}
    cond = {16: {"T1": 0.5, "FLAIR": 0.2}, 20: {"T1": 0.003, "FLAIR": 0.9}}
    for subset in S.G.SUBSETS:
        for u in S.G.RULED:
            for view in ("T1", "FLAIR"):
                for kind in ("code", "twin"):
                    key = f"{subset}/{u}/{kind}/{view}"
                    for mode in S.MODES:
                        f = dict.fromkeys(S.G.TABULAR, 0.0)
                        f["age"] = 1.0
                        if kind == "code":
                            f["gfap"] = 0.4 if mode == "spline" else 0.5
                            f["nfl"] = 0.02 if mode == "spline" else 0.4
                        edges = ["age -> image"] + (["image -- gfap"] if f["gfap"] else [])
                        a[f"{key}/{mode}"] = {"f": f, "image into node": dict.fromkeys(S.G.TABULAR, 0.0),
                                              "full sample": edges}
                        if mode == "single":
                            ref[f"{key}/linear/knowledge@{S.ALPHA}"] = {"f": dict(f), "full sample": edges
                                                                         + ["age -> mmse"]}
                    for test in S.TESTS:
                        b[f"{key}/{test}"] = {m: {c: {"p": 0.5, "rejected": 0.0} for c in S.CONDITIONS}
                                              for m in S.MARKERS}
                        if kind == "code":
                            b[f"{key}/{test}"]["ptau217"]["marginal"]["p"] = marg[u][view]
                            b[f"{key}/{test}"]["ptau217"]["age_sex"]["p"] = cond[u][view]
    report = {"settings": {"subsamples": 50}, "counts": {"all": 570, "heldout": 163}, "A": a, "B": b}
    return report, {"graphs": ref}


if __name__ == "__main__":
    unittest.main()
