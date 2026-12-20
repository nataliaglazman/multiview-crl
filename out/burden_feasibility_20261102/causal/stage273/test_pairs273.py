"""Tests for stage 273's check P (pairs273.py). Torch-free; stand-in data only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage273 && PYTHONPATH=.:../stage260:../stage222:../stage262:../stage244:. \
        OMP_NUM_THREADS=4 ~/miniconda3/envs/monai_env/bin/python -m unittest test_pairs273.py
"""

import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import memorisation as M
import pairs273 as P
import score262 as X
import score273 as T
import test_score262 as TS

ID = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")
# planted near-twins (from, to) by split and row: 3 held-out–held-out and 2 train–held-out, as check B found on ADNI
PLANTED = ((("val", 6), ("test", 4)), (("val", 11), ("val", 30)), (("test", 2), ("test", 41)),
           (("train", 10), ("val", 3)), (("train", 55), ("test", 20)))
UNITS = 24


def stand_in_codes(rng, n, seeds=T.SEEDS):
    """Six sides' stand-in codes, (2, n, UNITS) per seed: a shared curved part, a seed's own part and view noise."""
    z = rng.normal(size=(n, 8))
    out = {}
    for side in T.MEMORISED:
        for s in seeds:
            w = rng.normal(size=(8, UNITS)) / 3
            own = rng.normal(size=(n, 4)) @ rng.normal(size=(4, UNITS)) * 0.4
            base = np.tanh(z @ w) + own
            out[f"{side}_s{s}"] = np.stack([base + 0.3 * rng.normal(size=base.shape) for _ in range(2)])
    return out


def layout(root, planted=PLANTED):
    """stage 262's stand-in (manifest, anchors, E512 codes check B reads) with near-twins planted in every E512 seed's
    code, and stand-in exports for stage 273's six sides holding the same people in the same order."""
    ids = TS.stand_in(root, np.random.default_rng(9))
    n = len(ids)
    splits = {"train": slice(0, TS.N_TR), "val": slice(TS.N_TR, TS.N_TR + TS.N_VA),
              "test": slice(TS.N_TR + TS.N_VA, n)}
    for s in X.SEEDS:
        p = root / X.CODES.format(s)
        with np.load(p) as z:
            arrays = {k: z[k].copy() for k in z.files}
        for (sa, ia), (sb, ib) in planted:
            arrays[f"code_{sb}"][:, ib] = arrays[f"code_{sa}"][:, ia]
        np.savez(p, **arrays)
    codes = stand_in_codes(np.random.default_rng(4), n)
    for label, x in codes.items():
        side, s = T.side_of(label), T.seed_of(label)
        p = root / T.CODES[side].format(s)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"code_{k}": x[:, sl].astype(np.float32) for k, sl in splits.items()}
        arrays.update({f"ids_{k}": ids[sl] for k, sl in splits.items()})
        np.savez(p, **arrays)
    return ids


def position(split, row):
    return {"train": 0, "val": TS.N_TR, "test": TS.N_TR + TS.N_VA}[split] + row


class Removal(unittest.TestCase):
    def test_removal_and_pool(self):
        pairs = {(2, 13), (11, 15), (12, 17), (1, 4)}  # train–new, new–new, new–new, train–train; 10 training rows
        drop, pool = P.removal(pairs, 10, 8)
        self.assertEqual(drop.tolist(), [3, 5, 7])
        self.assertEqual(pool.tolist(), [0, 4, 6])

    def test_null_draws(self):
        pool = np.arange(3, 40)
        a, b = P.null_draws(pool, draws=6, k=5, seed=1), P.null_draws(pool, draws=6, k=5, seed=1)
        self.assertEqual([x.tolist() for x in a], [x.tolist() for x in b])
        for d in a:
            self.assertEqual(len(set(d.tolist())), 5)
            self.assertTrue(set(d.tolist()) <= set(pool.tolist()))
            self.assertEqual(d.tolist(), sorted(d.tolist()))


def fake_mem(delta=0.0, null_width=0.002, sides=None):
    """Six sides' own-part rows like stage 273's (three seeds), the drop without the pairs moved by delta (on the
    given sides; all by default)."""
    base = {"H": (0.47, 0.19), "R": (0.42, 0.12), "E512": (0.56, 0.09), "ae512": (0.015, 0.006),
            "H_10k": (0.47, 0.24), "R_10k": (0.19, 0.07)}
    mem = {}
    for side, (tr, new) in base.items():
        mem[side] = {}
        for i, seed in enumerate(("42", "1", "2")):
            t, nw = tr + 0.01 * i, new + 0.005 * i
            dl = delta if sides is None or side in sides else 0.0
            row = {name: {"train": t, "new": nw, "drop": t - nw, "new_without": nw - dl,
                          "drop_without": t - nw + dl} for name in P.PARTS}
            row["null_drop"] = list(t - nw + np.linspace(-null_width, null_width, 21))
            mem[side][seed] = row
    return mem


class Reading(unittest.TestCase):
    def test_rows_for_matches_the_measure(self):
        mem = fake_mem(delta=0.004)
        r = P.rows_for(mem["H"], "without")["42"]
        o = mem["H"]["42"]["own"]
        self.assertAlmostEqual(r["own"]["drop"], o["drop_without"], places=12)
        self.assertAlmostEqual(r["memorised_share"], 1 - o["new_without"] / o["train"], places=12)
        self.assertTrue(np.isnan(P.rows_for(mem["ae512"], "with")["42"]["memorised_share"]))

    def test_rule_p_words(self):
        for delta, sides, want in ((0.003, None, "not moved"), (-0.009, None, "not moved"), (0.015, ("H",), "slightly"),
                                   (0.03, ("H",), "moved"), (0.015, None, "moved")):  # the last moves ae512 past d*
            mem = fake_mem(delta, sides=sides)
            w, d = P.words(mem), P.nulls(mem)
            got = P.rule_p(d, w)
            self.assertEqual(got["word"], want, (delta, got))
        mem = fake_mem(0.0)
        w = P.words(mem)
        self.assertEqual(w["with"]["rule_m"]["H"], "memorised")
        self.assertEqual(w["with"]["rule_m"]["ae512"], "not memorised")
        self.assertEqual(w["with"]["rule_b"]["R-E512"]["word"], "less memorisation")
        self.assertEqual(w["with"]["rule_b"]["H-R"]["word"], "no difference")

    def test_a_word_change_is_moved(self):
        mem = fake_mem(0.0)
        for seed in ("42", "1", "2"):  # H_10k's shares sit just under .5; a small rise in its drop crosses
            o = mem["H_10k"][seed]["own"]
            o["new"] = o["train"] * 0.502
            o["drop"] = o["train"] - o["new"]
            o["new_without"] = o["train"] * 0.495
            o["drop_without"] = o["train"] - o["new_without"]
            mem["H_10k"][seed]["null_drop"] = [o["drop"]] * 5
        w, d = P.words(mem), P.nulls(mem)
        got = P.rule_p(d, w)
        self.assertEqual(got["word"], "moved")
        self.assertIn("rule M H_10k: partly → memorised", got["words_changed"])
        self.assertLess(got["largest_abs_delta_d"], P.SMALL)

    def test_gate_a_failing_leaves_rule_m_unresolved(self):
        mem = fake_mem(0.0)
        for seed in ("42", "1"):
            mem["ae512"][seed]["own"]["drop"] = 0.05
            mem["ae512"][seed]["own"]["new"] = mem["ae512"][seed]["own"]["train"] - 0.05
        w = P.words(mem)
        self.assertFalse(w["with"]["gate_a"])
        self.assertEqual(w["with"]["rule_m"]["H"], "unresolved")

    def test_nulls(self):
        mem = fake_mem(0.001, null_width=0.002)
        d = P.nulls(mem)["H"]["42"]
        self.assertAlmostEqual(d["delta_d"], 0.001, places=12)
        self.assertTrue(d["inside_null_5_95"])
        self.assertAlmostEqual(d["null_p50"], 0.0, places=12)
        self.assertGreater(d["percentile"], 0.5)
        far = P.nulls(fake_mem(0.02, null_width=0.002))["H"]["42"]
        self.assertFalse(far["inside_null_5_95"])
        self.assertEqual(far["percentile"], 1.0)

    def test_gates(self):
        mem = fake_mem(0.0)
        score = {"memorisation": {s: {k: {"own": dict(v["own"])} for k, v in r.items()} for s, r in mem.items()}}
        self.assertTrue(P.gate_g(mem, score)["passes"])
        score["memorisation"]["R"]["1"]["own"]["new"] += 2e-6
        g = P.gate_g(mem, score)
        self.assertFalse(g["passes"])
        self.assertEqual(g["failed"], ["R s1 new"])
        bank = json.loads((Path(__file__).resolve().parents[1] / "stage262" / "bank.json").read_text())
        res = {"pairs": {"shared": dict(P.EXPECTED), "per_seed": {k.split("_s")[1]: v["by_location"]
                         for k, v in bank["codes"].items() if k.startswith("E512_s")}},
               "same_people": True, "removed": 5}
        self.assertTrue(P.gate_q(res, bank)["passes"])
        for change in ("per_seed", "same_people", "removed", "shared"):
            bad = copy.deepcopy(res)
            if change == "per_seed":
                bad["pairs"]["per_seed"]["42"] = {"held-out–held-out": 3, "train–held-out": 2}
            elif change == "same_people":
                bad["same_people"] = False
            elif change == "removed":
                bad["removed"] = 4
            else:
                bad["pairs"]["shared"] = {"held-out–held-out": 3, "train–held-out": 1}
            self.assertFalse(P.gate_q(bad, bank)["passes"], change)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patch = mock.patch.multiple(P, NULL_DRAWS=4)
        cls.patch.start()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.ids = layout(cls.root)
        cls.out = cls.root / "pairs.json"
        P.check(cls.out, cls.root)
        cls.text = cls.out.read_text()
        cls.res = json.loads(cls.text)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.tmp.cleanup()

    def test_pairs_found_and_removed(self):
        self.assertEqual(self.res["pairs"]["shared"], P.EXPECTED)
        self.assertTrue(self.res["same_people"])
        self.assertEqual(self.res["removed"], 5)
        n_new = TS.N_VA + TS.N_TE
        self.assertEqual(self.res["subjects"], {"train": TS.N_TR, "new": n_new})
        self.assertEqual(self.res["pool"], n_new - 8)
        pairs, _, _ = P.find_pairs(self.root)
        want = {tuple(sorted((position(*a), position(*b)))) for a, b in PLANTED}
        self.assertEqual(pairs, want)
        drop, pool = P.removal(pairs, TS.N_TR, n_new)
        self.assertEqual(drop.tolist(), sorted(max(p) - TS.N_TR for p in want))
        self.assertFalse(set(pool.tolist()) & {i - TS.N_TR for p in want for i in p if i >= TS.N_TR})

    def test_with_equals_stage_273s_route(self):
        import seeds260

        codes, _, (n_train, _) = seeds260.load(T.paths(self.root))
        ref = T.memorised(codes, n_train)
        mem = self.res["memorisation"]
        self.assertEqual(sorted(mem), sorted(ref))
        for side in ref:
            for seed, r in ref[side].items():
                for name in P.PARTS:
                    for k in ("train", "new", "drop"):
                        self.assertEqual(mem[side][seed][name][k], r[name][k], (side, seed, name, k))

    def test_without_and_null_are_the_measure_on_subsets(self):
        import seeds260

        codes, _, (n_train, n_new) = seeds260.load(T.paths(self.root))
        red = seeds260.reduced_codes(codes, ["R"], n_train)
        rows = {T.seed_of(k): r for k, r in red.items() if T.side_of(k) == f"Rpc{T.REDUCED}"}
        split = {s: (r[:, :n_train], r[:, n_train:]) for s, r in rows.items()}
        parts, _ = M.decompose(split, 1, M.fold_labels(n_train))
        pairs, _, _ = P.find_pairs(self.root)
        drop, pool = P.removal(pairs, n_train, n_new)
        keep = np.setdiff1d(np.arange(n_new), drop)
        row = self.res["memorisation"]["R"]["1"]
        self.assertEqual(row["own"]["new_without"], M.agreement(parts["own"][1][:, keep]))
        draws = P.null_draws(pool, draws=4)
        for d, got in zip(draws, row["null_drop"]):
            k = np.setdiff1d(np.arange(n_new), d)
            self.assertEqual(got, row["own"]["train"] - M.agreement(parts["own"][1][:, k]))
        self.assertEqual(len(row["null_drop"]), 4)

    def test_read_and_privacy(self):
        import seeds260

        codes, _, (n_train, _) = seeds260.load(T.paths(self.root))
        score = self.root / "score.json"
        score.write_text(json.dumps({"memorisation": T.memorised(codes, n_train)}))
        bank = self.root / "bank.json"
        bank.write_text(json.dumps({"shared": {"E512": P.EXPECTED}, "codes": {
            f"E512_s{s}": {"by_location": v} for s, v in self.res["pairs"]["per_seed"].items()}}))
        v = P.read(self.out, score, bank, self.root / "pairs.txt", self.root / "pairs_rules.json")
        self.assertTrue(v["gate_q"]["passes"])
        self.assertTrue(v["gate_g"]["passes"])
        self.assertEqual(v["gate_g"]["worst"], 0.0)
        self.assertIn(v["rule_p"]["word"], ("not moved", "slightly", "moved"))
        for text in (self.text, (self.root / "pairs.txt").read_text(), (self.root / "pairs_rules.json").read_text()):
            self.assertIsNone(ID.search(text))
        with self.assertRaises(SystemExit):
            P.check(self.out, self.root)


class GateQFails(unittest.TestCase):
    def test_nothing_measured(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(P, NULL_DRAWS=2):
            root = Path(tmp)
            layout(root, planted=PLANTED[:4])
            out = root / "pairs.json"
            with self.assertRaises(SystemExit):
                P.check(out, root)
            res = json.loads(out.read_text())
            self.assertNotIn("memorisation", res)
            self.assertEqual(res["pairs"]["shared"], {"held-out–held-out": 3, "train–held-out": 1})


if __name__ == "__main__":
    unittest.main()
