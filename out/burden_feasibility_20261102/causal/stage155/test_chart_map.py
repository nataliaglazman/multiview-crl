"""Stage 155's toy test (no read map on the bank): the H verdicts and the floor mark, the curve ceiling's rotation and
its match with the pre-rule check, the row check on the charts, the unique share where the answer is known, and the
summary's tables on stage 149's records relabelled as charts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chart_map as C  # noqa: E402

KEPT = [True, False, True, True, True]  # stage 149's gate: ventricle is described only


class Verdicts(unittest.TestCase):
    def test_all_four_carried_and_brain_marked(self):
        self.assertEqual(C.rule([10, 0, 10, 9, 8], KEPT, [2, 0, 0, 0, 0]), (4, 4, "carries", [0]))

    def test_mark_needs_two_floors(self):
        self.assertEqual(C.rule([10, 0, 10, 9, 8], KEPT, [1, 0, 0, 0, 0])[3], [])

    def test_three_is_unresolved(self):
        self.assertEqual(C.rule([10, 0, 10, 7, 8], KEPT, [2, 0, 0, 0, 0])[:3], (3, 4, "unresolved"))

    def test_two_or_fewer_does_not_and_ventricle_never_counts(self):
        self.assertEqual(C.rule([7, 10, 10, 7, 8], KEPT, [2, 0, 0, 0, 0]), (2, 4, "does not", []))
        self.assertEqual(C.rule([0, 10, 0, 0, 0], KEPT, [2, 0, 0, 0, 0])[:3], (0, 4, "does not"))

    def test_eight_of_ten_is_the_line(self):
        self.assertEqual(C.rule([8, 0, 8, 8, 8], KEPT, [0] * 5)[2], "carries")
        self.assertEqual(C.rule([8, 0, 8, 8, 7], KEPT, [0] * 5)[2], "unresolved")

    def test_gate_is_stage_149s(self):
        kept, passed = C.M.gate(json.loads((C.STAGE149 / "ceiling.json").read_text()))
        self.assertTrue(passed)
        self.assertEqual(kept, KEPT)


class CurveCeiling(unittest.TestCase):
    def test_rotation_is_stage_149s(self):
        code, q = C.curve_code()
        s = C.G.standardized(C.F.factors("test"))
        np.testing.assert_allclose(q @ q.T, np.eye(10), atol=1e-12)
        np.testing.assert_allclose((C.M.ceiling_codes()["b"] @ q.T)[:, :7], s, atol=1e-10)
        unrotated = code @ q.T
        np.testing.assert_allclose(unrotated[:, :7], s, atol=1e-10)
        brain, lr = s[:, C.G.NAMES.index("brain")], s[:, C.G.NAMES.index("lr")]
        np.testing.assert_allclose(unrotated[:, 8], C.G.standardized((brain * lr)[:, None])[:, 0], atol=1e-10)

    def test_same_code_as_the_pre_rule_check(self):
        import unique_share_pre as U

        pre = U.codes()["ceiling (d) +3 curves, rotated"]
        np.testing.assert_allclose(C.curve_code()[0], pre, atol=1e-4)


class Rows(unittest.TestCase):
    def test_all_codes_present(self):
        for w in C.WIDTHS:
            for s in C.SEEDS:
                self.assertTrue(C.chart_path(w, s).exists(), (w, s))
        for s in C.SEEDS:
            self.assertTrue((C.CAUSAL / C.M10.format(s)).exists(), s)

    def test_permuted_rows_and_wrong_width_are_refused(self):
        path = C.chart_path(7, 66)
        emb = C.load_chart(path, 7)
        self.assertEqual({v: e.shape for v, e in emb.items()}, {"T1": (1000, 7), "FLAIR": (1000, 7)})
        with self.assertRaises(ValueError):
            C.load_chart(path, 8)
        bundle = dict(np.load(path, allow_pickle=True))
        bundle["z_content"] = bundle["z_content"][np.random.default_rng(0).permutation(len(bundle["z_content"]))]
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / path.name
            np.savez(bad, **bundle)
            with self.assertRaises(ValueError):
                C.load_chart(bad, 7)


class UniqueShare(unittest.TestCase):
    def test_independent_directions_are_unique(self):
        x = np.random.default_rng(0).standard_normal((300, 3))
        zw = C.R.whiten(x, C.R.REVISIONS[1])
        self.assertGreater(min(C.unique_share(zw, j) for j in range(3)), 0.8)

    def test_a_curve_is_not_unique_but_its_source_is(self):
        a = np.random.default_rng(1).standard_normal(150)
        x = np.concatenate([a, -a])  # symmetric: x and x^2 exactly uncorrelated, so whitening keeps both axes
        zw = C.R.whiten(np.column_stack([x, x ** 2]), C.R.REVISIONS[1])
        shares = sorted(C.unique_share(zw, j) for j in range(2))
        self.assertLess(shares[0], 0.2)  # x^2 from x
        self.assertGreater(shares[1], 0.8)  # x from x^2: the sign is lost


class Summary(unittest.TestCase):
    """Stage 149's M10 records relabelled as 7- and 8-unit charts, and its ceiling (b) as (d): the tables must build
    and H7 must read stage 149's B2 (2 of 4: it does not)."""

    def test_tables_on_relabelled_records(self):
        m10 = json.loads((C.STAGE149 / "read_map_codes.json").read_text())["codes"]
        m10 = [c for c in m10 if c["family"] == "M10"]
        ceiling = {c["family"]: c for c in json.loads((C.STAGE149 / "ceiling.json").read_text())["codes"]}
        records = [dict(c, family=f) for f in ("CHART7", "CHART8") for c in m10]
        records.append(dict(ceiling["CEILING_B"], family="CEILING_D", bundle="ceiling (d)"))
        unique = [{"name": f"ceiling ({k})", "family": "CEILING", "seed": None, "view": "both", "shares": [0.9] * 7}
                  for k in "abcd"]
        unique += [{"name": f"{n} s{s}", "family": n, "seed": s, "view": v, "shares": [0.05, 0.5, 0.95]}
                   for n in ("M10", "chart 7", "chart 8") for s in C.SEEDS for v in C.F.VIEWS]
        with tempfile.TemporaryDirectory() as d:
            charts, uniq = Path(d) / "charts.json", Path(d) / "unique.json"
            charts.write_text(json.dumps({"stage": 155, "codes": records}))
            uniq.write_text(json.dumps({"stage": 155, "codes": unique}))
            text = "\n".join(C.summary_lines(charts, uniq, Path(d) / "parity.txt", Path(d) / "test.txt"))
        self.assertIn("rule H7: 2 of 4 pieces the ceiling recovers carried (recovered in at least 8 of 10 7-unit "
                      "charts): it does not", text)
        self.assertIn("rule H8: 2 of 4", text)
        self.assertIn("reading (fixed in the rules): the spare-direction reading is not enough", text)
        self.assertIn("burden recovered in", text)
        self.assertIn("ceiling (d)", text)
        self.assertIn("0.50 (0.05) [1]", text)
        self.assertIn("parity with stage 149: not run yet", text)

    def test_summary_before_any_chart(self):
        with tempfile.TemporaryDirectory() as d:
            text = "\n".join(C.summary_lines(Path(d) / "c.json", Path(d) / "u.json", Path(d) / "p.txt",
                                             Path(d) / "t.txt"))
        self.assertIn("rule H7: not read (0 of 10 7-unit charts scored)", text)


if __name__ == "__main__":
    unittest.main()
