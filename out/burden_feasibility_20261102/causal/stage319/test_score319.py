"""Stage 319: the scorer on made-up codes whose answer is known, and the rules' wording. The anatomy reader is stage 251's
(tested there); here it is replaced by a planted answer."""
import argparse
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import score319 as S  # noqa: E402

UNITS, STOP = 64, 3000


def write_runs(root, steady, follow=1.0, second_path=0.0, seed=0):
    """Exports, curves, people and FreeSurfer values: codes whose true steadiness is steady[arm]; the first unit group
    carries ventricle size, of which each code follows `follow` of the change."""
    g = np.random.default_rng([319, seed])
    names = {"train": [f"998_S_{i:04d}" for i in range(400)], "val": [f"998_S_{i:04d}" for i in range(400, 480)],
             "test": [f"998_S_{i:04d}" for i in range(480, 530)]}
    two = names["train"][:120] + names["val"][:70] + names["test"][:40] + [f"998_S_{i:04d}" for i in range(530, 554)]
    everyone = names["train"] + names["val"] + names["test"] + two[-24:]
    at = {s: i for i, s in enumerate(everyone)}
    n = len(everyone)
    size, change = g.standard_normal(n), 0.5 * g.standard_normal(n)
    facts = {s: {k: float(v) for k, v in zip(S.CHANGES, np.r_[g.standard_normal(1), size[i], g.standard_normal(3)])}
             for s, i in at.items()}
    later = {s: {**{k: v + 0.5 * float(g.standard_normal()) for k, v in facts[s].items()},
                 "ventricle": float(size[i] + change[i])} for s, i in at.items()}
    (root / "exports").mkdir()
    (root / "curves").mkdir()
    (root / "visits").mkdir()
    for arm in S.ARMS:
        for run_seed in S.SEEDS:
            stable, moves, out = g.standard_normal((2, n, 40)), g.standard_normal((2, n, 40)), []
            for view in range(2):
                mix = np.linalg.qr(g.standard_normal((UNITS, 41)))[0].T
                rho = steady[arm]
                z1 = np.sqrt(rho) * stable[view] + np.sqrt(1 - rho) * g.standard_normal((n, 40))
                z2 = np.sqrt(rho) * stable[view] + np.sqrt(1 - rho) * moves[view]
                scale = np.linspace(2, 1, 40)
                out.append([(np.c_[z * scale, 2.5 * (size + f * change)] @ mix).astype(np.float32) for z, f in ((z1, 0), (z2, follow))])
            code1, code2 = (np.stack([out[v][k] for v in range(2)]) for k in range(2))
            pick = lambda c, who: c[:, [at[s] for s in who]]
            again = pick(code1, two) + second_path * g.standard_normal((2, len(two), UNITS)).astype(np.float32)
            name = f"adni_visits_{arm}_made_s{run_seed}_step{STOP:05d}"
            meta = {"run": name, "step": STOP, "trained": True}
            np.savez(root / "exports" / f"{name}.npz", **{f"code_{s}": pick(code1, w) for s, w in names.items()},
                     **{f"ids_{s}": np.array(w) for s, w in names.items()}, meta=json.dumps(meta))
            np.savez(root / "exports" / f"{name}_visits.npz", code_visit1=again, code_visit2=pick(code2, two),
                     subjects=np.array(two), meta=json.dumps(meta))
            (root / "curves" / f"{arm}_s{run_seed}.json").write_text(json.dumps(
                {"stop": STOP, "last": 20000, "loss": 0.1, "rank": {"t1": 40.0, "flair": 40.0}}))
    with open(root / "visits" / "people.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "fs_uid1", "fs_uid2", "scanner1", "scanner2"])
        w.writeheader()
        w.writerows({"subject": s, "fs_uid1": s, "fs_uid2": s + "later", "scanner1": "A", "scanner2": "AB"[i % 4 == 0]}
                    for i, s in enumerate(two))
    keep = np.ones(len(two), bool)
    keep[:12] = keep[120:130] = False  # twelve training people and ten validation people whose visits do not line up
    np.save(root / "visits" / "keep.npy", keep)
    np.save(root / "visits" / "alignment.npy", np.random.default_rng(1).uniform(0.7, 1, (len(two), 2)))
    with open(root / "anchors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "fs_imageuid"])
        w.writeheader()
        w.writerows({"subject": s, "fs_imageuid": s} for s in names["train"])
    values = {**facts, **{s + "later": v for s, v in later.items()}}
    return lambda path: values.get


def run(root, anatomy=0.0, half=0.01):
    a = argparse.Namespace(out=str(root / "score.json"), exports=str(root / "exports"), curves=str(root / "curves"),
                           visits=str(root / "visits"), anchors=str(root / "anchors.csv"), freesurfer="", manifest="", bank2="")
    S.anatomy = lambda *_: {k: {"F minus S": {"heldout": {"point": anatomy, "lo": anatomy - half, "hi": anatomy + half}}}
                            for k in ("whole", "own")}
    S.score(a)
    S.rules(root / "score.json", root / "rules.txt")
    text = (root / "score.json").read_text()
    return json.loads(text), (root / "rules.txt").read_text(), text


class Score(unittest.TestCase):
    def case(self, steady, **k):
        anatomy = {x: k.pop(x) for x in ("anatomy", "half") if x in k}
        with tempfile.TemporaryDirectory() as tmp:
            S.freesurfer_by_uid = write_runs(Path(tmp), steady, **k)
            return run(Path(tmp), **anatomy)

    def test_a_steadier_arm_is_found_and_no_id_leaves(self):
        s, words, text = self.case({"S": 0.80, "F": 0.90})
        self.assertIn("VERDICT: steadier, without losing anatomy", words)
        self.assertGreater(s["steadiness"]["F minus S"]["point"], 0.05)
        self.assertEqual((s["people"]["scored"], s["people"]["trained"], s["people"]["left out, visits do not line up"]),
                         (124, 108, 22))
        self.assertEqual(len(s["steadiness"]["by group (described)"]), 4)
        self.assertEqual(s["people"]["for the patterns"], 280)
        self.assertNotIn("998_S_", text)
        self.assertTrue(s["gate 3 passes"])

    def test_equal_arms_read_no_difference_and_anatomy_can_be_the_price(self):
        _, words, _ = self.case({"S": 0.85, "F": 0.85}, anatomy=-0.06)
        self.assertIn("VERDICT: no difference, at the cost of anatomy", words)

    def test_the_change_readout_follows_a_followed_change_only(self):
        s, _, _ = self.case({"S": 0.85, "F": 0.85}, follow=1.0, seed=1)
        t, _, _ = self.case({"S": 0.85, "F": 0.85}, follow=0.0, seed=1)
        for arm in S.ARMS:
            self.assertGreater(s["change (described)"]["ventricle"][arm]["r2"], 0.4)
            self.assertGreater(s["change (described)"]["ventricle"][arm]["slope"], 0.5)
            self.assertLess(t["change (described)"]["ventricle"][arm]["r2"], 0.1)
            self.assertLess(s["change (described)"]["brain"][arm]["r2"], 0.1)

    def test_a_different_first_visit_stops_the_reading(self):
        s, words, _ = self.case({"S": 0.80, "F": 0.90}, second_path=3.0)
        self.assertFalse(s["gate 3 passes"])
        self.assertIn("Gate 3 FAILS", words)
        self.assertNotIn("VERDICT", words)

    def test_the_verdicts(self):
        d = lambda p, lo, hi, *seeds: {"point": p, "interval": [lo, hi], "seeds": dict(zip("abc", seeds or (p, p, p)))}
        for want, x in (("steadier", d(.05, .04, .06)), ("steadier", d(.03, .001, .06)), ("no difference", d(.0, -.01, .01)),
                        ("no difference", d(.02, .012, .028)), ("less steady", d(-.05, -.06, -.04)), ("unresolved", d(.025, .015, .035)),
                        ("unresolved", d(.05, .04, .06, .08, .09, -.02)), ("unresolved", d(.04, -.01, .09))):
            self.assertEqual(S.verdict(x), want, x)

    def test_weighted_correlation(self):
        g = np.random.default_rng(0)
        x, y = g.standard_normal((2, 50, 3))
        w = g.multinomial(50, np.full(50, 0.02), 4).astype(float)
        got = S.weighted_r(x, y, np.vstack([np.ones(50), w]))
        for i, row in enumerate(np.vstack([np.ones(50), w])):
            rows = np.repeat(np.arange(50), row.astype(int))
            np.testing.assert_allclose(got[i], [np.corrcoef(x[rows, j], y[rows, j])[0, 1] for j in range(3)], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
