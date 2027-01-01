"""Every verdict and every reading of stage 306's rules, on made-up numbers."""
import itertools, unittest
import numpy as np
import score306 as S


class Rules(unittest.TestCase):
    def test_rule1(self):
        self.assertEqual([S.rule1([.5] * n + [.1] * (5 - n)) for n in range(6)], ["misses it"] * 2 + ["not settled"] * 2 + ["holds it"] * 2); self.assertEqual(S.rule1([.40] * 5), "holds it"); self.assertEqual(S.rule1([.399] * 5), "misses it")

    def test_rule2(self):
        for g, w in (((-.03, -.05, .02), "caught up"), ((0, -.02, .024), "caught up"), ((0, -.03, .025), "partly"), ((.025, .001, .05), "still behind"), ((.05, .04, .06), "still behind"), ((.03, -.01, .07), "partly"), ((.02, .01, .03), "partly")): self.assertEqual(S.rule2(g), w, g)

    def test_rule3(self):
        for r, w in (((1.0, .9, 1.2), "as easy"), ((1.09, .9, 1.26), "not decided"), ((1.25, 1.01, 1.5), "harder"), ((1.3, .99, 1.6), "not decided"), ((1.15, 1.05, 1.24), "not decided")): self.assertEqual(S.rule3(r), w, r)

    def test_rule4(self):
        self.assertEqual(S.rule4("caught up", "caught up"), "the one-scan lead is gone"); self.assertEqual(S.rule4("still behind", "still behind"), "the lead stays"); self.assertEqual(S.rule4("caught up", "still behind"), "partly")

    def test_readings(self):
        """The table in NOTES.md, over every combination: only its four rows make a claim."""
        got = {}
        for a, b, c, t in itertools.product(("holds it", "misses it", "not settled"), ("caught up", "still behind", "partly"), ("as easy", "harder", "not decided"), (True, False)): got.setdefault(S.reading(a, b, c, t).split(":")[0], []).append((a, b, c, t))
        self.assertEqual(len(got["IT ONLY NEEDED WIDTH"]), 2); self.assertEqual(len(got["SAME CONTENT, HARDER TO USE"]), 2); self.assertEqual({x[3] for x in got["STILL MISSES IT"]}, {True}); self.assertEqual(len(got["STILL MISSES IT"]), 3); self.assertEqual(len(got["NOT A FAIR TEST"]), 3); self.assertEqual(len(got["MIXED"]), 54 - 10)
        self.assertTrue(S.reading("holds it", "caught up", "harder", True, reader=False).startswith("NOT READ")); self.assertTrue(S.reading("holds it", "caught up", "harder", True, adjusts=False).startswith("NOT READ"))

    def test_draws(self):
        """The interval covers a known gap and a known ratio, and the studies are shared by both sides."""
        r = np.random.default_rng(0); study = r.normal(0, .2, 200); a, b = .06 + study + r.normal(0, .01, (5, 200)), .01 + study + r.normal(0, .01, (10, 200)); lo, hi = S.draws(a, b, S.GAP, r, 2000); self.assertTrue(lo < .05 < hi and hi - lo < .01, (lo, hi)); lo, hi = S.draws(2 * b[:5], b, S.RATIO, r, 2000); self.assertTrue(1.9 < lo < 2 < hi < 2.1, (lo, hi))

    def test_studies_are_new(self):
        """No study of the preparation (task seeds 0-99 and 300-499 on 1,000 people; 0-9 and, in the first try of rule 3, 100-109 on 250) is used by the rules, and the four small groups are separate."""
        self.assertEqual((min(S.AVERAGE), max(S.AVERAGE), len(S.AVERAGE)), (100, 299, 200)); self.assertEqual(len(set(S.GROUPS.ravel())), 1000); self.assertEqual((min(S.SMALL), len(S.SMALL) * len(S.GROUPS)), (200, 200))


if __name__ == "__main__": unittest.main()
