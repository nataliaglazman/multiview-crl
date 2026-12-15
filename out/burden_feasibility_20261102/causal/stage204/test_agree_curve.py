"""Stage 204's scorer on stand-ins (fake IDs, random codes; no ADNI data). Run from the repo root:

    PYTHONPATH=out/burden_feasibility_20261102/causal/stage204:out/burden_feasibility_20261102/causal/stage202:\
out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. python -m unittest discover \
        -s out/burden_feasibility_20261102/causal/stage204 -p 'test_agree_curve.py'
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import agree_curve as AC


def fake_score193(path, losses):
    ev = {f"u_s{s}": [{"step": st, "heldout_loss": losses[s][i]} for i, st in enumerate((0,) + AC.STEPS)]
          for s in AC.SEEDS}
    Path(path).write_text(json.dumps({"evaluations": ev}))


class Rules(unittest.TestCase):
    def groups(self, curve, noise=0.002):
        rng = np.random.default_rng(0)
        g = {str(st): {"a": a, "samples": list(a + noise * rng.standard_normal(200)), "pairs": 6}
             for st, a in zip(AC.STEPS, curve)}
        return g

    def test_falls_late(self):
        g = self.groups([.70, .78, .80, .79, .77, .75, .74, .73, .72, .72])
        e = AC.rule_e(g)
        self.assertEqual((e["verdict"], e["s_star"]), ("agreement falls late", 6000))

    def test_level(self):
        e = AC.rule_e(self.groups([.60, .65, .70, .71, .72, .72, .72, .725, .72, .72]))
        self.assertEqual(e["verdict"], "level")

    def test_rule_l(self):
        g = self.groups([.72] * 10)
        g["L"] = {"a": .78, "samples": list(np.full(200, .78)), "pairs": 6}
        self.assertTrue(AC.rule_l(g)["verdict"].startswith("stopping"))
        g["L"] = {"a": .73, "samples": list(np.full(200, .73)), "pairs": 6}
        self.assertEqual(AC.rule_l(g)["verdict"], "no help")

    def test_stopping_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            losses = {s: [9.0] + [2.0] * 10 for s in AC.SEEDS}
            losses[1][3] = 0.5  # step 6,000
            fake_score193(Path(tmp) / "s.json", losses)
            self.assertEqual(AC.stopping_steps(Path(tmp) / "s.json"), {42: 2000, 1: 6000, 2: 2000})


class EndToEnd(unittest.TestCase):
    def test_score_and_rules(self):
        rng = np.random.default_rng(1)
        n_tr, n_va, n_te, d = 50, 15, 15, 6
        ids = {"train": [f"F{i:03d}" for i in range(n_tr)], "val": [f"V{i:03d}" for i in range(n_va)],
               "test": [f"T{i:03d}" for i in range(n_te)]}
        content = {k: rng.standard_normal((len(v), 4)) for k, v in ids.items()}
        with tempfile.TemporaryDirectory() as tmp:
            ex = Path(tmp) / "exports"
            ex.mkdir()
            runs = [AC.U_RUN.format(s) for s in AC.SEEDS] + [AC.R_RUN]
            for run in runs:
                mix = rng.standard_normal((4, d))
                for st in AC.STEPS:
                    arrays = {}
                    for split, c in content.items():
                        noise = (st / 20000) * rng.standard_normal((2, len(c), d))
                        arrays[f"code_{split}"] = (np.stack([c @ mix] * 2) + noise).astype(np.float32)
                        arrays[f"ids_{split}"] = np.asarray(ids[split])
                    np.savez(ex / f"{AC.ckpt(run, st)}.npz", **arrays)
            fake_score193(Path(tmp) / "s193.json", {s: [9.0] + list(np.linspace(2, 1, 10)) for s in AC.SEEDS})
            out = Path(tmp) / "score.json"
            AC.score(out, ex, Path(tmp) / "s193.json")
            sc = json.loads(out.read_text())
            self.assertEqual(len(sc["groups"]), 11)
            self.assertTrue(all(g["pairs"] == 6 for g in sc["groups"].values()))
            self.assertIn("R_onto_U", sc["groups"]["2000"])
            self.assertGreater(sc["groups"]["2000"]["a"], sc["groups"]["20000"]["a"])  # noise grows with the step
            res = AC.rules(out, Path(tmp) / "s193.json")
            self.assertFalse(res["gates"]["R"])  # stand-ins cannot reproduce stage 189's value
            self.assertTrue(res["gates"]["T"])


if __name__ == "__main__":
    unittest.main()
