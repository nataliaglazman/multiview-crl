"""Stage 327: the verdicts on made-up totals, where F's loss is general (every measure by its strength), in particular (more in
what changes), or nothing; and the gates' words."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import codes327 as C  # noqa: E402
import curves327 as Q  # noqa: E402
import rules327 as R  # noqa: E402

DRAWS, PER = 200, 60
CHANGES = ("brain", "ventricle", "hippocampus", "thickness", "wmh")
RATES = [r for r in csv.DictReader(open(HERE / "rates.csv"))]
LOST, KIND = np.array([float(r["does_not_last"]) for r in RATES]), np.array([r["family"] for r in RATES])
GROUP = np.array([r["group"] for r in RATES])
SETS = {"L": GROUP == "lasting", "K": GROUP == "changing", "middle": GROUP == "middle", "M": GROUP != ""}
NAMES = list(SETS) + [f"C {m}, {g}" for m in CHANGES for g in R.GROUPS]


def totals(root, general=0.0, extra=0.0, c=0.0, new=None, codes=1e-4, runs=0.004, seed=0, strong=0.1, slow=1200):
    """reads.npz and gates.json. A measure's reading grows with training to its own strength (what changes is `strong` stronger).
    slow: the steps learning takes (F stops earlier, so with slow learning it also reads less for that reason).
    F loses the share `general` of every reading, `extra` x its lost share more, and `c` of the change slope (new people `new`)."""
    g = np.random.default_rng(seed)
    top = 0.15 + 0.3 * g.random(len(RATES)) + strong * (GROUP == "changing")
    wobble = g.standard_normal((PER + 1, len(RATES))) * 0.01  # a resample moves every checkpoint alike
    wobble[0] = 0
    move = {n: np.r_[0, 0.02 * g.standard_normal(DRAWS)] for n in NAMES}
    jobs, rows, r2 = [], [], []
    for s in C.SEEDS:
        for arm in C.ARMS:
            own, own_c = runs * g.standard_normal(len(RATES)), runs * g.standard_normal()
            for step in ((0,) if arm == "S" else ()) + C.STEPS:
                f, grown = arm == "F" and step > 0, 0.3 + 0.7 * (1 - np.exp(-step / slow))
                per = top * grown * (1 - f * general) - f * extra * LOST * top + own
                value = {k: np.resize(per[who].mean() + wobble[:, who].mean(1), DRAWS + 1) for k, who in SETS.items()}
                for m in CHANGES:
                    for who in R.GROUPS:
                        fall = c if who != "new people" or new is None else new
                        value[f"C {m}, {who}"] = 0.7 * grown * (1 - f * fall) + own_c + move[f"C {m}, {who}"]
                rows.append(np.stack([value[n] for n in NAMES]))
                r2.append(per + wobble)
                jobs.append(f"{arm}_{s}_{step}")
    np.savez(root / "reads.npz", reads=np.stack(rows), quantities=np.array(NAMES), jobs=np.array(jobs), r2=np.stack(r2),
             measures=np.array([r["measure"] for r in RATES]))
    pair = {arm: [0.28, 0.2801] for arm in C.ARMS}
    (root / "gates.json").write_text(json.dumps({
        "1 codes: largest relative difference from stage 319's at the stops": codes, "2 anatomy M at the stops, here and in stage 319": pair,
        "3 change slopes at the stops, here and in stage 319": {"brain S": [0.7, 0.701]},
        "4 new people's first visit prepared again, lowest correlation of its codes at a trained checkpoint": 0.99,
        "stops": {"S_s42": 5750, "S_s1": 5250, "S_s2": 4000, "F_s42": 3750, "F_s1": 3250, "F_s2": 4000}}))


def verdicts(**k):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        totals(root, **k)
        sys.argv = ["rules327.py", *(str(root / x) for x in ("reads.npz", "gates.json")), str(HERE / "rates.csv"),
                    *(str(root / x) for x in ("score.json", "rules.txt"))]
        R.main()
        text = (root / "rules.txt").read_text()
        return text, json.loads((root / "score.json").read_text()) if (root / "score.json").exists() else None


A, B = "A: change slope at the stops, new people", "B: extra loss of what changes, at equal strength"


class Rules(unittest.TestCase):
    def test_a_general_loss_is_not_called_particular_even_where_what_changes_is_stronger(self):
        text, s = verdicts(general=0.15, c=0.17, strong=0.2)
        self.assertIn("VERDICT A: the fall is there in the new people too", text)
        self.assertIn("VERDICT B: F loses no more of what changes than of the rest\n", text)
        d = s["readings"]
        self.assertLess(d["at the stops, K"]["point"], d["at the stops, L"]["point"] - 0.02)  # the raw falls would mislead
        self.assertLess(abs(d[B]["point"]), 0.01)

    def test_a_particular_loss_is_found_beside_a_general_one(self):
        text, s = verdicts(general=0.05, extra=4.0, c=0.17)
        self.assertIn("VERDICT B: F loses what changes in particular", text)
        d = s["readings"][B]
        level = 0.4  # the strength of a changing measure, about: the extra loss is 4 x span x strength
        self.assertAlmostEqual(d["point"], -4 * s["span"] * level, delta=0.02)
        self.assertLess(s["readings"]["B without the kinds"]["point"], 0)

    def test_a_fall_only_in_the_old_people_does_not_repeat(self):
        text, s = verdicts(c=0.17, new=0.0, slow=300)
        self.assertIn("VERDICT A: the fall in the new people is less than half of stage 319's", text)
        self.assertLess(s["readings"]["at the stops, C, stage 319's people"]["hi"], 0)

    def test_the_interval_holds_both_noises(self):
        _, near = verdicts(runs=0.004, slow=300)
        _, far = verdicts(runs=0.04, slow=300)
        for name in (A, B):
            a, b = near["readings"][name], far["readings"][name]
            self.assertGreater(b["runs"], 4 * a["runs"])
            self.assertAlmostEqual((b["hi"] - b["lo"]) / 4, (b["people"] ** 2 + b["runs"] ** 2 / 3) ** 0.5, places=9)

    def test_a_failed_gate_reads_nothing(self):
        text, s = verdicts(codes=0.05)
        self.assertIn("nothing is read", text)
        self.assertNotIn("VERDICT", text)
        self.assertIsNone(s)

    def test_the_verdict_words(self):
        d = lambda lo, hi: {"lo": lo, "hi": hi}
        for want, x in (("is there", d(-.2, -.01)), ("less than half", d(-.04, -.01)), ("less than half", d(-.04, .03)), ("unresolved", d(-.06, .01))):
            self.assertIn(want, R.verdicts(x, d(-1, 1), 0.6)[0])
        for want, x in (("what changes in particular", d(-.05, -.01)), ("a little more", d(-.015, -.002)), ("no more", d(-.015, .03)),
                        ("no more", d(.01, .03)), ("unresolved", d(-.03, .01))):
            self.assertIn(want, R.verdicts(d(-1, 1), x, 0.6)[1])


class Curves(unittest.TestCase):
    def test_the_line_through_s(self):
        level = np.linspace(0, 1, 9)[:, None] * np.ones((1, 3))
        np.testing.assert_allclose(Q.at_same(level, 2 * level + 1, np.array([.1, .55, 1.2])), [1.2, 2.1, 3.4])

    def test_less_training_alone_leaves_no_gap_at_the_same_level(self):
        t = np.arange(1, 25) / 24
        level, value = (np.repeat(x[:, None], 3, 1) for x in (0.3 * t**0.5, 0.9 * t))
        self.assertLess(Q.near(value, 12)[0] - Q.near(value, 20)[0], -0.2)
        np.testing.assert_allclose(Q.same_level(level, value, 20, level, value, 12), 0, atol=5e-3)

    def test_matched_gives_back_a_planted_extra_loss(self):
        g = np.random.default_rng(1)
        s = 0.1 + 0.6 * g.random((3, 192))
        level_loss = lambda s: 0.2 * s * (1 - s)
        f = s - level_loss(s) - 0.5 * LOST + 0.03 * (KIND == "TA")
        got = Q.matched(f, s, LOST, KIND, 0.03)
        np.testing.assert_allclose(got, -0.5 * 0.03, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
