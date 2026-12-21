"""Tests for stage 288's scorer (score288.py). Stand-in exports only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage288 && \
        PYTHONPATH=.:../stage260:../stage222:../stage251:../stage272 ~/miniconda3/envs/monai_env/bin/python -m unittest test_score288

The cluster's score() runs end to end on stand-in exports, validation curves and autoencoder losses (the anatomy
readout needs FreeSurfer, so it is replaced by a stand-in block in its format). One test checks the InfoNCE against the
trainer's own torch code (training.losses), so the repo root must be importable (added below).
"""

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import score272
import score288 as P

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
N_TRAIN, N_VAL, N_TEST = 300, 136, 132
N_NEW = N_VAL + N_TEST
SHARED = 6
STOPS = {512: {42: 8000, 1: 16000, 2: 8000}, 256: {42: 6000, 1: 6000, 2: 4000}}  # others: 10,000
NOISE = {256: 0.1, 8: 1.5}  # the codes' noise: 256 separates the views better than 512, 8 worse (others 0.4)
AE_TEST = {512: 0.30, 256: 0.31, 128: 0.30, 64: 0.32, 32: 0.33, 16: 0.35, 8: 0.29}  # 8 lower, 64 and below higher


def quiet(f, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args, **kwargs)


def save(path, code, ids, step=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if step is None else {"meta": json.dumps({"run": path.stem, "step": step, "units": code.shape[2]})}
    np.savez(path, code_train=code[:, :N_TRAIN], code_val=code[:, N_TRAIN:N_TRAIN + N_VAL],
             code_test=code[:, N_TRAIN + N_VAL:], ids_train=ids[:N_TRAIN], ids_val=ids[N_TRAIN:N_TRAIN + N_VAL],
             ids_test=ids[N_TRAIN + N_VAL:], **extra)


def views(rng, z, units, noise):
    mix = rng.normal(size=(z.shape[1], units))
    return np.stack([z @ mix + noise * rng.normal(size=(len(z), units)) for _ in range(2)]).astype(np.float32)


def curve_of(stop, codes_by_step):
    """A validation curve in job_train.sh's format, the logged loss being the scorer's own on the stand-in codes, plus
    a ramp that puts the lowest value at ``stop``."""
    rows = [{"step": 0, "heldout_loss": 2.04, "top1": 0.8, "train_top1": 0.87, "subjects": N_VAL,
             "effective_rank": {"t1": 3.0, "flair": 3.0}}]
    for t in P.CKPT_STEPS:
        val = codes_by_step[t][:, N_TRAIN:N_TRAIN + N_VAL].astype(np.float64)
        rows.append({"step": t, "heldout_loss": P.consecutive_loss(val[0], val[1]), "top1": 0.99, "train_top1": 0.99,
                     "subjects": N_VAL, "effective_rank": {"t1": 5.0, "flair": 5.0}})
    return rows


def stand_in(root, rng):
    """Exports in the real layouts under root (the cluster's adni/ folder): stage 272's and this stage's checkpoint
    exports, curves, the autoencoders' trained.npz (stage 175's for 512 and 64) and ae_losses.json. Each step's code
    is a fresh draw; the draws are placed by their validation loss, the lowest at the stand-in's stopping point and
    higher ones further from it (a noise ramp alone left 256 units' lowest loss at 2,000 steps by chance)."""
    z = rng.normal(size=(N_TRAIN + N_NEW, SHARED))
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(N_TRAIN + N_NEW)])
    root = Path(root)
    val = slice(N_TRAIN, N_TRAIN + N_VAL)
    for w in P.WIDTHS:
        for s in P.SEEDS:
            stop = STOPS.get(w, {}).get(s, 10000)
            draws = [views(rng, z, w, NOISE.get(w, 0.4) * (1 + 0.5 * abs(t - stop) / 20000)) for t in P.CKPT_STEPS]
            draws.sort(key=lambda c: P.consecutive_loss(c[0, val].astype(np.float64), c[1, val].astype(np.float64)))
            by_step = dict(zip(sorted(P.CKPT_STEPS, key=lambda t: (abs(t - stop), t)), draws))
            for t in P.CKPT_STEPS:
                save(P.ckpt_export(root, w, s, t), by_step[t], ids, t)
            path = P.curve_path(root, w, s)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"run": P.RUN.format(w=w, s=s), "curve": curve_of(stop, by_step)}))
            save(P.ae_dir(root, w, s) / "trained.npz", views(rng, z, w, 0.5), ids)
    losses = {}
    for w in P.WIDTHS:
        for i, s in enumerate(P.SEEDS):
            losses[P.AE_RUN.format(w=w, s=s)] = {"units": w, "edge": 96, "seed": s, "views": {
                v: {"train": 0.2, "val": 0.25, "test": AE_TEST[w] + 0.001 * i, "recorded_val": 0.25, "val_gap": 1e-7,
                    "epoch": 50, "epochs_run": 100, "stopped": "patience"} for v in ("t1", "flair")}}
    (root / "stage288").mkdir(parents=True, exist_ok=True)
    (root / "stage288" / "ae_losses.json").write_text(json.dumps(losses))
    return ids


def fake_anatomy(points, fixed):
    """An anatomy block in score288's format: each difference's held-out point with a +-.01 interval; M per side from
    ``fixed`` (else .2)."""
    out = {"subjects": {"train": N_TRAIN, "heldout": N_NEW}, "measures": 12}
    for tb in P.TABLES:
        m = {x: {"seeds": 3, "all": {"point": 0.2, "lo": 0.19, "hi": 0.21},
                 "heldout": {"point": fixed.get((x, tb), 0.2), "lo": 0.19, "hi": 0.21}} for x in P.ANATOMY}
        diffs = {}
        for x, y in P.DIFFS:
            d = points.get((x, y, tb), 0.0)
            diffs[f"{x}-{y}"] = {"all": {"point": 0.0, "lo": -0.01, "hi": 0.01},
                                 "heldout": {"point": d, "lo": d - 0.01, "hi": d + 0.01}}
        out[tb] = {"readable": 10, "M": m, "seeds": {f"{x}_s{s}": {"all": 0.2, "heldout": 0.2} for x in P.ANATOMY
                                                       for s in P.SEEDS}, "diffs": diffs}
    return out


POINTS = {("C128", "C512", "whole"): 0.05, ("C8", "C512", "own"): -0.06, ("A16", "A512", "whole"): -0.04,
          ("C512", "A512", "whole"): 0.045, ("C512", "A512", "own"): 0.05}
FIXED = {("C512", "whole"): P.GATE_C_M["whole"], ("C512", "own"): P.GATE_C_M["own"],
         ("A512", "whole"): P.GATE_A_M["whole"], ("A512", "own"): P.GATE_A_M["own"]}


def finals_text():
    lines = []
    for w in P.WIDTHS:
        for s in P.SEEDS:
            run = P.RUN.format(w=w, s=s)
            last = "0.006" if not (w == 16 and s == 2) else "3.000"  # C16 seed 2 fails gate L
            lines += [f"{run}: gpu Tesla V100-SXM2-32GB, 32768 MiB", f"{run}: step    50 global 4.370 1.19s/step",
                      f"{run}: step 20000 global {last} 0.83s/step"]
    return "\n".join(lines) + "\n"


class Words(unittest.TestCase):
    def test_rule_l(self):
        self.assertEqual(P.word_l([0.1, 0.2, 0.3], [0.4, 0.5, 0.6]), "lower loss")
        self.assertEqual(P.word_l([0.7, 0.8, 0.9], [0.4, 0.5, 0.6]), "higher loss")
        self.assertEqual(P.word_l([0.1, 0.2, 0.45], [0.4, 0.5, 0.6]), "no clear difference")
        self.assertEqual(P.word_l([0.4, 0.2, 0.3], [0.4, 0.5, 0.6]), "no clear difference")  # a tie is not below
        self.assertEqual(P.word_l([0.1, 0.2], [0.4, 0.5, 0.6]), "described (fewer than three seeds)")

    def test_rules_a_b_s_are_stage_267s(self):
        for d in (-0.1, -0.08, -0.05, 0.0, 0.0799, 0.08, 0.2):
            self.assertEqual(P.word_b(d), score272.word_b(d))
        for point in (-0.05, -0.03, -0.01, 0.0, 0.01, 0.03, 0.05):
            for half in (0.005, 0.02, 0.04):
                d = {"point": point, "lo": point - half, "hi": point + half}
                self.assertEqual(P.word_a(d), score272.word_a(d))
                self.assertEqual(P.word_s(d), score272.word_s(d))
        for name in ("D_STAR", "MARGIN_B", "MARGIN_S", "COST", "LEVEL", "LEVEL_INTERVAL", "TOL", "REDUCED"):
            self.assertEqual(getattr(P, name), getattr(score272, name), name)

    def test_reading(self):
        self.assertEqual(P.width_reading({"rule L": "lower loss", "rule A (whole)": "level"}),
                         ("better", ["rule L: lower loss"]))
        self.assertEqual(P.width_reading({"rule L": "higher loss", "rule B": "no difference"}),
                         ("worse", ["rule L: higher loss"]))
        self.assertEqual(P.width_reading({"rule L": "higher loss", "rule B": "less memorisation"}),
                         ("mixed", ["rule B: less memorisation", "rule L: higher loss"]))
        self.assertEqual(P.width_reading({"rule L": "no clear difference", "rule A (own)": "unresolved",
                                          "rule S": "no different"}), ("no different", []))
        self.assertEqual(P.width_reading({"rule A (whole)": "gains anatomy", "rule S": "agrees less"})[0], "mixed")

    def test_loss_answer(self):
        self.assertEqual(P.loss_answer({256: "lower loss", 8: "higher loss"}), "optimised at a narrower width (256 units)")
        self.assertEqual(P.loss_answer({256: "no clear difference", 8: "higher loss"}), "not optimised by narrowing")
        self.assertEqual(P.loss_answer({256: "no clear difference"}), "no width changes it clearly")

    def test_notes_name_the_words(self):
        notes = " ".join((HERE / "NOTES.md").read_text().split())
        for words in ("**lower loss**", "**higher loss**", "**no clear difference**", "**better:**", "**worse:**",
                      "**mixed:**", "**no different:**", "**optimised at a narrower width**",
                      "**not optimised by narrowing**", "**no width changes it clearly**",
                      "**the contrastive code reads more**", "**reads less**"):
            self.assertIn(words, notes)
        for value in ("8,000 / 16,000 / 8,000", ".179809, .234971, .113000", ".280704 whole, .232381 own", ".968716",
                      ".240432", ".184586", ".017227, .008160, .006073"):
            self.assertIn(value, notes)
        self.assertEqual(P.GATE_C_A, 0.968716)
        self.assertEqual(P.WIDTHS, (512, 256, 128, 64, 32, 16, 8))


class Loss(unittest.TestCase):
    def test_infonce_is_the_trainers(self):
        """score288.infonce against the trainer's torch code: standardize_contrastive_code, then losses.infonce_loss
        with the cosine, cross-view negatives only, temperature .1 (main_conv_synthetic.contrastive_loss's path)."""
        sys.path.insert(0, str(ROOT))
        import torch

        import training.losses as losses
        import training.main_conv_synthetic as T

        rng = np.random.default_rng(0)
        for units in (8, 16, 512):
            t1 = rng.normal(size=(32, units)).astype(np.float32)
            flair = (t1 + 0.3 * rng.normal(size=(32, units))).astype(np.float32)
            hz = T.standardize_contrastive_code(torch.from_numpy(np.stack([t1, flair])))
            want = float(losses.infonce_loss(hz, sim_metric=torch.nn.CosineSimilarity(dim=-1),
                                             criterion=torch.nn.CrossEntropyLoss(), tau=0.1,
                                             estimated_content_indices=[list(range(units))], subsets=[(0, 1)],
                                             cross_view_negs_only=True))
            self.assertAlmostEqual(P.infonce(t1, flair), want, delta=1e-5, msg=f"{units} units")

    def test_consecutive_and_random_batches(self):
        rng = np.random.default_rng(1)
        t1 = rng.normal(size=(75, 8))
        flair = t1 + 0.2 * rng.normal(size=(75, 8))
        want = np.mean([P.infonce(t1[:32], flair[:32]), P.infonce(t1[32:64], flair[32:64])])  # 11 left out
        self.assertAlmostEqual(P.consecutive_loss(t1, flair), want, places=12)
        plan = P.split_plan(156, 288)
        self.assertEqual(len(plan), P.SPLITS)
        for split in plan[:5]:
            self.assertEqual(split.shape, (4, 32))
            self.assertEqual(len(np.unique(split)), 128)
        again = P.split_plan(156, 288)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(plan, again)))
        self.assertEqual(P.top1(t1, t1), 1.0)

    def test_stopping_rule_is_stage_272s(self):
        for stop in (2000, 8000, 20000):
            curve = [{"step": 0, "heldout_loss": 0.01}] + [
                {"step": t, "heldout_loss": 0.05 + 0.001 * abs(t - stop) / 1000} for t in P.CKPT_STEPS]
            self.assertEqual(P.stopping_point(curve), score272.stopping_point(curve))
            self.assertEqual(P.stopping_point(curve), stop)
        tie = [{"step": t, "heldout_loss": 0.05} for t in (0, *P.CKPT_STEPS)]
        self.assertEqual(P.stopping_point(tie), 2000)


class Paths(unittest.TestCase):
    def test_job_scripts_match_the_scorer(self):
        job = (HERE / "job_train.sh").read_text()
        self.assertIn("RUN=adni_n4_96_codebatch_predict0_c${WIDTH}_20k_j3_aeenc_scanonly_s$SEED", job)
        self.assertEqual(P.RUN.format(w=64, s=1), "adni_n4_96_codebatch_predict0_c64_20k_j3_aeenc_scanonly_s1")
        self.assertIn('"$O/curves/$TAG.json"', job)
        self.assertIn("TAG=c${WIDTH}_s$SEED", job)
        self.assertEqual(P.curve_path("/a", 64, 1), Path("/a/stage288/curves/c64_s1.json"))
        self.assertEqual(P.curve_path("/a", 512, 1), Path("/a/stage272/curves/R_s1.json"))
        self.assertIn("out=$O/exports_ckpt/${RUN}_step${k}k.npz", job)
        self.assertEqual(P.ckpt_export("/a", 8, 2, 4000).name, f"{P.RUN.format(w=8, s=2)}_step4k.npz")
        self.assertEqual(re.search(r'case " (.*?) " in \*" \$WIDTH "', job)[1].split(),
                         [str(w) for w in P.NEW])
        self.assertIn("--cut-residual", job)
        self.assertIn('--content-units "$WIDTH"', job)
        ae = (HERE / "job_ae.sh").read_text()
        self.assertIn("for units in 256 128 32 16 8; do", ae)
        self.assertIn("for units in 512 64; do", ae)
        self.assertEqual(tuple(sorted(set(P.WIDTHS) - {256, 128, 32, 16, 8}, reverse=True)), P.AE_REUSED)
        self.assertIn('out=$O/ae/$tag', ae)
        self.assertEqual(P.ae_dir("/a", 32, 1), Path("/a/stage288/ae/ae96_u32_s1"))
        self.assertEqual(P.ae_dir("/a", 512, 1), Path("/a/stage175/ae96_u512_s1"))
        self.assertIn('"$O/ae_losses.json"', ae)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name) / "adni"
        cls.ids = stand_in(root, np.random.default_rng(288))
        a = SimpleNamespace(adni=str(root), bank2="-", anchors="-", freesurfer="-", manifest="-")
        cls.score_path = Path(cls.tmp.name) / "score.json"
        with mock.patch.object(P, "anatomy", lambda codes, a: fake_anatomy(POINTS, FIXED)):
            quiet(P.score, str(cls.score_path), a)
        cls.sc = json.loads(cls.score_path.read_text())
        cls.finals = Path(cls.tmp.name) / "finals.txt"
        cls.finals.write_text(finals_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_no_subject_id(self):
        text = self.score_path.read_text()
        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", text))

    def test_stops_and_gate_g(self):
        for w in P.WIDTHS:
            for s in P.SEEDS:
                self.assertEqual(self.sc["stops"][f"{w}_{s}"], STOPS.get(w, {}).get(s, 10000))
        gaps = [g for r in self.sc["losses"].values() for g in r["gaps"].values()]
        self.assertEqual(len(gaps), 21 * 10)
        self.assertLess(max(gaps), 1e-12)

    def gates_as_stand_in(self):
        """Gate R's constants set to the stand-in's own values (the real ones refuse the stand-in)."""
        mem, cells = self.sc["memorisation"], self.sc["agreement"]["cells"]
        return {"GATE_STOPS": dict(STOPS[512]),
                "GATE_C_DROPS": {s: mem["C512"][str(s)]["own"]["drop"] for s in P.SEEDS},
                "GATE_A_DROPS": {s: mem["A512"][str(s)]["own"]["drop"] for s in P.SEEDS},
                "GATE_C_A": cells["C256-C512"]["A"]["kernel"]["a"]["median"]}

    def test_real_gates_refuse_the_stand_in(self):
        v = quiet(P.rules, self.score_path, self.finals)
        self.assertFalse(v["gates"]["R"])
        self.assertEqual(v["answers"], {"C": "not read (gate R)", "A": "not read (gate R)"})

    def test_rules_at_the_stand_ins_gates(self):
        with mock.patch.multiple(P, **self.gates_as_stand_in()):
            v = quiet(P.rules, self.score_path, self.finals)
        g = v["gates"]
        self.assertTrue(g["R"] and g["G_C"] and g["G_A"])
        self.assertEqual(g["kept"]["C16"], [42, 1])  # seed 2 fails gate L
        c, a = v["families"]["C"]["widths"], v["families"]["A"]["widths"]
        self.assertEqual(c[256]["words"]["rule L"], "lower loss")
        self.assertEqual(c[8]["words"]["rule L"], "higher loss")
        self.assertEqual(c[16]["words"]["rule L"], "described (fewer than three seeds)")
        self.assertEqual(c[128]["words"]["rule A (whole)"], "gains anatomy")
        self.assertEqual(c[8]["words"]["rule A (own)"], "costs anatomy")
        self.assertIn("rule B", c[32]["words"])
        self.assertNotIn("rule B", c[16]["words"])
        self.assertIn("drops", c[16])
        self.assertEqual(c[8]["reading"], "worse")
        self.assertEqual(v["families"]["C"]["loss_answer"], "optimised at a narrower width (256 units)")
        self.assertEqual(a[8]["words"]["rule L"], "lower loss")
        self.assertEqual(a[64]["words"]["rule L"], "higher loss")
        self.assertEqual(a[16]["words"]["rule A (whole)"], "costs anatomy")
        self.assertEqual(v["cross"][512]["whole"]["word"], "the contrastive code reads more")
        self.assertEqual(v["cross"][256]["own"]["word"], "level")

    def test_a_failed_loss_gate_stops_rule_l(self):
        sc = json.loads(self.score_path.read_text())
        sc["ae_losses"]["ae96_u8_s1"]["views"]["t1"]["val_gap"] = 0.01
        bad = Path(self.tmp.name) / "score_bad.json"
        bad.write_text(json.dumps(sc))
        with mock.patch.multiple(P, **self.gates_as_stand_in()):
            v = quiet(P.rules, bad, self.finals)
        self.assertFalse(v["gates"]["G_A"])
        self.assertEqual(v["families"]["A"]["widths"][8]["words"]["rule L"], "not read (gate G)")
        self.assertEqual(v["families"]["C"]["widths"][8]["words"]["rule L"], "higher loss")


if __name__ == "__main__":
    unittest.main()
