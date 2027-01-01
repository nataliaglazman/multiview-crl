"""Tests of score316.py (stage 316). Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python test_score316.py            # the rule, the loss, the gate: seconds
    python test_score316.py full T     # two rehearsals from stored codes and made-up logs, in the scratch folder T
Rehearsal 1: stage 300's codes as the 20,000-step codes and C's as the 80,000-step ones, loss down to 1.2: the gap is fully closed.
Rehearsal 2: stage 300's codes at both steps, the loss flat at C's level: nothing changed."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score316 as M  # noqa: E402


class Rule(unittest.TestCase):
    def test_lines(self):
        done, not_done = [True] * 4, [False, False, True, True]
        for shares, fin, want in (([.8, .9, .7, 1.0], done, "most"), ([.75] * 4, not_done, "most"), ([.74, .74, .9, .1], done, "part"),
                                  ([.5] * 4, not_done, "not settled"), ([.5] * 4, [False, True, True, True], "part"),
                                  ([.24, .1, .3, 0], done, "does not explain"), ([.25] * 4, done, "part"), ([-.1] * 4, not_done, "not settled")):
            self.assertIn(want, M.verdict(shares, fin)[1], (shares, fin))

    def test_finished(self):
        self.assertTrue(M.finished(1.7, 2.2, 1.3))   # near C's
        self.assertFalse(M.finished(2.0, 2.4, 1.3))  # above, still falling
        self.assertTrue(M.finished(2.5, 2.55, 1.3))  # above, flat

    def test_loss_is_the_trainers(self):
        import torch

        import warm

        args = warm.run_args()
        args.contrastive_loss_type, args.content_channels, args.patch_loss_weight = "infonce", 8, 0.0
        model = warm.T.build_encoder(warm.run_args())
        sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
        self.assertEqual(args.tau, M.TAU)
        rng = np.random.default_rng(0)
        shared = rng.normal(size=(60, 8))
        code = np.stack([shared + .4 * rng.normal(size=(60, 8)) + .5 for _ in range(2)])
        from data.cluster_batches import nearest_neighbours
        nn = nearest_neighbours(np.concatenate(list(code), 1), 31)
        want = [float(warm.T.contrastive_loss(torch.tensor(np.concatenate([c[[i, *nn[i]]] for c in code])), model, args, sim, crit, None)) for i in range(60)]
        self.assertAlmostEqual(M.matching_loss(code), np.mean(want), places=6)
        self.assertAlmostEqual(M.matching_loss(np.ones((2, 60, 8))), 2 * np.log(32), places=3)

    def test_gate(self):
        rng = np.random.default_rng(1)
        M.CODES.clear()
        for p in M.PARCELS:
            for s in M.SEEDS:
                M.CODES[("E300", p, s)] = rng.normal(size=(2, 50, 8))
                M.CODES[(M.FIRST, p, s)] = M.CODES[("E300", p, s)] + 1e-6
        a = dict.fromkeys(M.PARCELS, .85)
        self.assertTrue(M.gate_s(a, a)["same_runs"])
        M.CODES[(M.FIRST, "g05", 167)] = M.CODES[("E300", "g05", 167)][:, ::-1]
        g = M.gate_s({**a, "g05": .95}, a)
        self.assertTrue(g["passes"] and not g["same_runs"])
        self.assertFalse(M.gate_s({**a, "g05": .95, "g01": .7}, a)["passes"])


def rehearse(root):
    procs = []
    for case in ("closed", "same"):
        folder = Path(root) / case
        (folder / "codes").mkdir(parents=True, exist_ok=True)
        for s in M.SEEDS:
            e = np.load(M.D / f"causal/stage300/codes/er_s{s}.npz")
            c = np.load(M.D / f"causal/stage286/codes/r275_s{s}.npz")
            for p in M.PARCELS:
                first, last = e["code_test"][:, :, M.cut(p)], (c if case == "closed" else e)["code_test"][:, :, M.cut(p)]
                np.savez(folder / "codes" / f"{p}_s{s}.npz", test_20000=first, test_80000=last, train_20000=first, train_80000=last, zc_test=e["zc_test"],
                         meta=json.dumps({"bank": f"x_{p}", "seed": str(s), "steps": [20000, 80000]}))
                end = 1.2
                lines = [f"step {k:5d} global {4.4 + (end - 4.4) * max(0, min(1, (k - 20000) / 45000)):.3f} 0.27s/step" for k in range(50, 80001, 50)]
                (folder / f"{M.P}_{p}_codebatch_predict0_c8_80k_s{s}.log").write_text("header\n" + "\n".join(lines) + "\nDONE\n")
        procs.append((case, subprocess.Popen([sys.executable, str(HERE / "score316.py"), "--codes", str(folder / "codes"), "--logs", str(folder), "--out",
                                              str(folder / "out"), "--workers", "3"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
    for case, p in procs:
        text = p.communicate()[0]
        print(f"======== {case}\n{text}")
        if p.returncode:
            raise SystemExit(f"{case} failed")
    old = json.loads((M.D / "causal/stage300/run/seeds.json").read_text())
    worst = 0.0
    for case in ("closed", "same"):
        r = json.loads((Path(root) / case / "out" / "score.json").read_text())
        for arm, name in (("E300", "ER"), ("C40000", "R")):
            for p in M.PARCELS:
                for ij, v in r["pairs"][f"{arm}/a/{p}"].items():
                    worst = max(worst, abs(v - old[f"block/{name}/{int(p[1:])}/seed"][ij]["kernel"]))
        want = ("most", 1.0) if case == "closed" else ("does not explain", 0.0)
        assert want[0] in r["rule"]["reading"] and abs(r["rule"]["median_share"] - want[1]) < 1e-9, r["rule"]
        assert r["gate_s"]["same_runs"], r["gate_s"]
    print(f"both rehearsals read as they should; seed agreement against stage 300's stored pairs, largest difference {worst:.1e}")
    assert worst < 1e-9


if __name__ == "__main__":
    if sys.argv[1:2] == ["full"]:
        rehearse(sys.argv[2])
    else:
        unittest.main()
