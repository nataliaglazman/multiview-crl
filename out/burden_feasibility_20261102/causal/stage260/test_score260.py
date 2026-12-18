"""Tests for stage 260's parts L and W scorer (score260.py). Torch-free; stand-in numbers only (no ADNI data). Run from
the repo root:

cd /home/ng24/projects/multiview-crl && D=out/burden_feasibility_20261102 && \
    PYTHONPATH=$D/causal/stage260:$D/causal/stage251:$D/causal/stage187:$D/causal/stage90:$D:out/regional_pilot_20261028/shim:. \
    ~/miniconda3/envs/monai_env/bin/python -m unittest $D/causal/stage260/test_score260.py
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import adni_anchors as A
import code_to_code as T
import recross as RC
import retrain as RT
import score251 as P251
import score260 as X


def stand_in_reps(rng, n_tr=90, n_he=40, units=12, labels=("c512_s42", "E512_s42")):
    """Representations in adni_anchors' layout (rep[3]: training rows per view, rep[4]: held-out rows per view)."""
    reps = {}
    for lab in labels:
        rep = [None] * 5
        rep[3] = [rng.normal(size=(n_tr + 10, units)) for _ in range(2)]
        rep[4] = [rng.normal(size=(n_he + 5, units)) for _ in range(2)]
        reps[lab] = rep
    rows_tr, rows_he = np.arange(5, 5 + n_tr), np.arange(2, 2 + n_he)
    z = np.vstack([reps[labels[0]][3][0][rows_tr], reps[labels[0]][4][0][rows_he]])
    y = np.tanh(z[:, :4] @ rng.normal(size=(4, 6))) + 0.3 * rng.normal(size=(n_tr + n_he, 6))
    return reps, rows_tr, rows_he, y


def stand_in_stats(seed=0, n_measures=14, n_boot=40, sides=X.SIDES):
    rng = np.random.default_rng(seed)
    r2, boot, r2h, booth = {}, {}, {}, {}
    for side in sides:
        for s in X.SEEDS:
            label = f"{side}_s{s}"
            for v in X.VIEWS:
                r2.setdefault(label, {})[v] = {"kernel": rng.normal(0.2, 0.05, n_measures),
                                               "linear": rng.normal(0.1, 0.05, n_measures)}
                r2h.setdefault(label, {})[v] = {"kernel": rng.normal(0.18, 0.05, n_measures)}
                boot[(label, v)] = rng.normal(0.2, 0.05, (n_boot, n_measures))
                booth[(label, v)] = rng.normal(0.18, 0.05, (n_boot, n_measures))
    return r2, boot, r2h, booth, rng.random(n_measures) > 0.3


class Reader(unittest.TestCase):
    def test_old_grid_is_recross_predict_k(self):
        rng = np.random.default_rng(1)
        x_tr, x_he = rng.normal(size=(120, 15)), rng.normal(size=(30, 15))
        y = np.sin(x_tr[:, :3] @ rng.normal(size=(3, 5))) + 0.2 * rng.normal(size=(120, 5))
        theirs = RC.predict_k(x_tr, x_he, y)
        X.RECORD.clear()
        X.CURRENT["label"] = "test"
        ours = X.make_predict_k(X.GRIDS["old"])(x_tr, x_he, y)
        for ro in ("linear", "kernel"):
            np.testing.assert_array_equal(ours[ro], theirs[ro])
        rec = X.RECORD["test"]
        self.assertEqual(int(rec["setting"].sum()), 5)
        self.assertEqual(int(rec["first"].sum()), 5)
        self.assertEqual(int(rec["linear"].sum()), 5)

    def test_wide_grid_contains_the_old(self):
        old, wide = X.GRIDS["old"], X.GRIDS["wide"]
        for key in ("gammas", "alphas"):
            self.assertTrue(set(old[key]) <= set(wide[key]), key)
        self.assertTrue(all(np.isclose(wide["ridge"], a).any() for a in old["ridge"]))

    def test_read_is_retrain_read(self):
        rng = np.random.default_rng(2)
        reps, rows_tr, rows_he, y = stand_in_reps(rng)
        n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
        folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=181), A.boot_indices(n - n_tr, seed=181)
        theirs = RT.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        original = RC.predict_k
        try:
            RC.predict_k = X.make_predict_k(X.GRIDS["old"])
            X.RECORD.clear()
            ours = X.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        finally:
            RC.predict_k = original
        self.assertIs(RC.predict_k, original)
        for a, b in zip(ours, theirs):
            self.assertEqual(sorted(a), sorted(b))
        for lab in reps:
            for v in X.VIEWS:
                for ro in T.READOUTS:
                    np.testing.assert_array_equal(ours[0][lab][v][ro], theirs[0][lab][v][ro])
                np.testing.assert_array_equal(ours[2][lab][v]["kernel"], theirs[2][lab][v]["kernel"])
                np.testing.assert_array_equal(ours[1][(lab, v)], theirs[1][(lab, v)])
                np.testing.assert_array_equal(ours[3][(lab, v)], theirs[3][(lab, v)])
        # every fit counted under its own representation: folds x views fits, each over y's columns
        for lab in reps:
            self.assertEqual(int(X.RECORD[lab]["setting"].sum()), len(folds) * 2 * y.shape[1])

    def test_settings_summary_ends(self):
        grid = X.GRIDS["old"]
        rec = {"a": {"setting": np.array([4, 0, 0, 0, 0, 0, 0, 0, 4]), "first": np.eye(13, dtype=np.int64)[0] * 8,
                     "linear": np.eye(13, dtype=np.int64)[12] * 8}}
        s = X.settings_summary(rec, grid)
        self.assertEqual(s["per"]["a"]["fits"], 8)
        self.assertAlmostEqual(s["per"]["a"]["gamma_low"], 0.5)
        self.assertAlmostEqual(s["per"]["a"]["gamma_high"], 0.5)
        self.assertAlmostEqual(s["per"]["a"]["alpha_low"], 0.5)
        self.assertAlmostEqual(s["per"]["a"]["first_low"], 1.0)
        self.assertAlmostEqual(s["per"]["a"]["linear_high"], 1.0)
        self.assertEqual(s["all"]["fits"], 8)


class Stats(unittest.TestCase):
    def test_arm_stats_is_stage_251s_on_its_codes(self):
        r2, boot, r2h, booth, readable = stand_in_stats()
        ours = X.arm_stats(r2, boot, r2h, booth, readable)
        theirs = P251.arm_stats(r2, boot, r2h, booth, readable)
        for side in X.CODE_SIDES:
            self.assertEqual(ours["M"][side], theirs["M"][side])
        for name in X.PIECES_W:
            self.assertEqual(ours["diffs"][name], theirs["pieces"][name])
        for lab in theirs["seeds"]:
            self.assertEqual(ours["seeds"][lab], theirs["seeds"][lab])

    def test_layer_pieces_add_up(self):
        r2, boot, r2h, booth, readable = stand_in_stats(1)
        d = X.arm_stats(r2, boot, r2h, booth, readable)["diffs"]
        for split in ("all", "heldout"):
            # Ecode - Chidden = rank + Cout... : Emap - Chidden = maps + pool + head; Ecode - Ccode = rank
            total = sum(d[p][split]["point"] for p in ("maps", "pool", "head"))
            m = X.arm_stats(r2, boot, r2h, booth, readable)["M"]
            self.assertAlmostEqual(total, m["Emap100"][split]["point"] - m["Chidden100"][split]["point"], places=12)
            chain = d["Eout"][split]["point"] + total + d["Cout"][split]["point"]
            self.assertAlmostEqual(chain, d["rank"][split]["point"], places=12)


def words_of(**given):
    """{piece: {table: word}}, every piece 'part' unless given (one word for both tables)."""
    return {p: {t: given.get(p, "part") for t in X.TABLES} for p in X.PIECES_L}


class Words(unittest.TestCase):
    def test_reading_l(self):
        self.assertEqual(X.reading_l(words_of(rank="none", pool="carries"))["word"], "the cap")
        r = X.reading_l(words_of(rank="carries", pool="carries", head="carries"))
        self.assertEqual(r["named"], ["pool", "head"])
        self.assertEqual(r["lines"], [X.CONSEQUENCE["pool"], X.CONSEQUENCE["head"]])
        self.assertEqual(X.reading_l(words_of(rank="part", maps="carries"))["named"], ["maps"])
        self.assertEqual(X.reading_l(words_of(rank="carries"))["word"], "spread over C's layers")
        self.assertEqual(X.reading_l(words_of(rank="part"))["word"], "described")
        w = words_of(rank="carries", pool="carries")
        w["pool"]["own"] = "part"  # a piece is named only when it carries on both tables
        self.assertEqual(X.reading_l(w)["word"], "spread over C's layers")

    def test_rule_w(self):
        old = {p: {t: X.WORDS_251[p] for t in X.TABLES} for p in X.PIECES_W}
        self.assertEqual(X.rule_w(old, json.loads(json.dumps(old)))["word"], "stand")
        wide = json.loads(json.dumps(old))
        wide["net"]["own"] = "part"
        r = X.rule_w(old, wide)
        self.assertEqual(r["word"], "change")
        self.assertEqual(r["changed"], ["net on the own table: carries → part"])

    def test_words_use_stage_251s_verdict(self):
        r2, boot, r2h, booth, readable = stand_in_stats(2)
        st = X.arm_stats(r2, boot, r2h, booth, readable)
        an = {"old": {t: st for t in X.TABLES}}
        w = X.words(an, "old", X.PIECES_L)
        for p, (x, y) in X.PIECES_L.items():
            want = P251.verdict(st["diffs"][p]["heldout"], X.seeds_of(st, x), X.seeds_of(st, y))
            self.assertEqual(w[p]["whole"], want)


def fake_score(seed=3, gate_e=True):
    r2, boot, r2h, booth, readable = stand_in_stats(seed)
    an = {"subjects": {"train": 710, "heldout": 272}, "measures": 14, "settings": {}}
    grid_rec = {lab: {"setting": np.ones(len(g["gammas"]) * len(g["alphas"]), dtype=np.int64),
                      "first": np.ones(len(g["ridge"]), dtype=np.int64), "linear": np.ones(len(g["ridge"]), dtype=np.int64)}
                for lab, g in [("x", X.GRIDS["old"])]}
    for reader in X.READERS:
        an[reader] = {t: X.arm_stats(r2, boot, r2h, booth, readable) for t in X.TABLES}
        rec = grid_rec if reader == "old" else {"x": {
            "setting": np.ones(len(X.GRIDS["wide"]["gammas"]) * len(X.GRIDS["wide"]["alphas"]), dtype=np.int64),
            "first": np.ones(17, dtype=np.int64), "linear": np.ones(17, dtype=np.int64)}}
        an["settings"][reader] = {t: X.settings_summary(rec, X.GRIDS[reader]) for t in X.TABLES}
    view = {"min_corr": 1.0, "max_rms_over_sd": 0.0}
    layers = {f"{k}_s{s}": {"gate_e": {"passes": gate_e, "views": [view, view]}, "kept": {"code": [0.9, 0.8]}}
              for k in ("C", "E") for s in X.SEEDS}
    return {"loaded": sorted(r2), "missing": [], "layers": layers, "anatomy": an}


class Rules(unittest.TestCase):
    def run_rules(self, sc, **patches):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "score.json").write_text(json.dumps(sc, default=lambda o: o.tolist()))
            with mock.patch.multiple(X, **patches) if patches else mock.patch.object(X, "SEEDS", X.SEEDS):
                v = X.rules(Path(tmp, "score.json"), Path(tmp, "rules.txt"), Path(tmp, "rules.json"))
                text = Path(tmp, "rules.txt").read_text()
        return v, text

    def own_gates(self, sc):
        an = sc["anatomy"]
        r = {t: {x: an["old"][t]["M"][x]["heldout"]["point"] for x in X.GATE_R[t]} for t in X.TABLES}
        o = {t: {x: an["old"][t]["M"][x]["heldout"]["point"] for x in X.GATE_O[t]} for t in X.TABLES}
        return {"GATE_R": r, "GATE_O": o}

    def test_random_stand_ins_fail_gates_r_and_o(self):
        v, text = self.run_rules(fake_score())
        self.assertFalse(v["gates"]["R"])
        self.assertFalse(v["gates"]["O"])
        self.assertTrue(v["gates"]["E"])
        self.assertEqual(v["part_l"]["reading"], "not read (a gate fails)")
        self.assertEqual(v["part_w"]["rule"], "not read (gate O fails)")
        self.assertTrue(text.startswith("Stage 260, parts L and W"))

    def test_reads_with_the_stand_ins_own_values(self):
        sc = fake_score()
        v, text = self.run_rules(sc, **self.own_gates(sc))
        self.assertTrue(v["gates"]["R"] and v["gates"]["O"] and v["gates"]["E"])
        self.assertIn(v["part_l"]["reading"]["word"], ("the cap", "spread over C's layers", "described")
                      + tuple(", ".join(X.NAMES[p] for p in c) for c in (("maps",), ("pool",), ("head",))))
        self.assertEqual(v["part_w"]["rule"]["word"], "stand")  # both readers given the same numbers
        self.assertIn("READING (part L)", text)
        self.assertIn("RULE W: STAND", text)

    def test_gate_e_and_t_stop_part_l_only(self):
        sc = fake_score(gate_e=False)
        v, _ = self.run_rules(sc, **self.own_gates(sc))
        self.assertFalse(v["gates"]["E"])
        self.assertEqual(v["part_l"]["reading"], "not read (a gate fails)")
        self.assertIn("rule", v["part_w"])
        self.assertNotEqual(v["part_w"]["rule"], "not read (gate O fails)")
        sc = fake_score()
        for reader in X.READERS:
            for t in X.TABLES:
                sc["anatomy"][reader][t]["M"]["Cpool100"]["seeds"] = 2
        v, _ = self.run_rules(sc, **self.own_gates(sc))
        self.assertFalse(v["gates"]["T"]["Cpool100"])
        self.assertEqual(v["part_l"]["reading"], "not read (a gate fails)")


class Paths(unittest.TestCase):
    def test_codes_are_stage_251s_files(self):
        p = X.paths("/root")
        for side in X.CODE_SIDES:
            self.assertEqual(str(p[f"{side}_s1"]), str(Path("/root") / P251.RUNS[side].format(1)))
        self.assertEqual(str(p["Cmap100_s2"]), "/root/stage260/layers/Cmap100_s2.npz")


if __name__ == "__main__":
    unittest.main()
