"""Tests for stage 251's score251.py (rules in causal/stage251/NOTES.md), on stand-in numbers (no ADNI data). Run from the
repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage251:\
out/burden_feasibility_20261102/causal/stage228:out/burden_feasibility_20261102/causal/stage187:\
out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    ~/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage251/test_score251.py
"""

import argparse
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage228"))
sys.path.insert(0, str(HERE))
import score251 as R  # noqa: E402

REF_HELD = {"whole": {"c512": 0.181832, "ae512": 0.240432}, "own": {"c512": 0.118369, "ae512": 0.184586}}
REF_ALL = {"whole": {"c512": 0.198875, "ae512": 0.259399}, "own": {"c512": 0.157863, "ae512": 0.228235}}


def s(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


def table(held, every, spread=0.003, half=0.01):
    """One table of a fake score: M per side, each seed's M (point ± spread), the pieces and G (point ± half)."""
    m = {x: {"seeds": 3, "heldout": s(held[x], held[x] - 0.03, held[x] + 0.03),
             "all": s(every[x], every[x] - 0.02, every[x] + 0.02)} for x in held}
    seeds = {f"{x}_s{sd}": {"heldout": held[x] + off, "all": every[x] + off}
             for x in held for sd, off in zip(R.SEEDS, (-spread, 0.0, spread))}

    def d(x, y):
        out = {}
        for split, src in (("heldout", held), ("all", every)):
            p = src[x] - src[y]
            out[split] = s(p, p - half, p + half)
        return out

    return {"readable": 192, "M": m, "seeds": seeds, "pieces": {p: d(x, y) for p, (x, y) in R.PIECES.items()},
            "G": d(*R.GAP), "described": {}}


def fake_score(arms=None, refs=None, spread=0.003, half=0.01, drop=()):
    """arms: {table: {"E512": M, "P512": M}} held out (all subjects .015 higher); refs override stage 187's values."""
    arms = arms or {"whole": {"E512": 0.235, "P512": 0.238}, "own": {"E512": 0.176, "P512": 0.180}}
    an = {"subjects": {"train": 710, "heldout": 272}, "measures": 253}
    for t in R.TABLES:
        held = {**REF_HELD[t], **arms[t], **((refs or {}).get(t, {}))}
        every = {**REF_ALL[t], **{x: v + 0.015 for x, v in arms[t].items()}}
        an[t] = table(held, every, spread, half)
        for label in drop:
            del an[t]["seeds"][label]
    loaded = sorted(f"{x}_s{sd}" for x in (*R.ARMS, *R.REFS) for sd in R.SEEDS if f"{x}_s{sd}" not in drop)
    return {"loaded": loaded, "missing": sorted(drop), "anatomy": an}


def finals_text(e_last=0.010, p_last=0.300, skip=(), gpu="Tesla V100-SXM2-32GB, 32768 MiB"):
    """finals.txt as job_s251_score.sh writes it, with the trainer's own line formats."""
    lines = []
    for s_ in R.SEEDS:
        run = R.RUN_NAME["E512"].format(s_)
        if "E512" not in skip:
            lines += [f"{run}: gpu {gpu}",
                      f"{run}: step     0 val top-1 0.150 (train 0.170) top-1@32 0.400 | GAP top-1 0.1 | held-out loss "
                      "4.800 | rank T1 3.1",
                      f"{run}: step    50 global 6.200 0.80s/step",
                      f"{run}: step 20000 val top-1 0.970 (train 1.000) top-1@32 0.990 | GAP top-1 0.1 | held-out loss "
                      "0.180 | rank T1 3.1",
                      f"{run}: step 20000 global {e_last:.3f} 0.79s/step"]
        run = R.RUN_NAME["P512"].format(s_)
        if "P512" not in skip:
            lines += [f"{run}: gpu {gpu}",
                      f"{run}: step     0 held-out reconstruction loss 0.74500",
                      f"{run}: step    50 global 12.000 recon 0.744 0.90s/step",
                      f"{run}: step 10000 held-out reconstruction loss 0.32000",
                      f"{run}: step 20000 held-out reconstruction loss 0.31000",
                      f"{run}: step 20000 global 9.000 recon {p_last:.3f} 0.88s/step",
                      f"{run}: best held-out reconstruction at step 14000"]
    for s_ in R.SEEDS:
        lines.append(f"ae96_u512_s{s_}: validation t1 0.24050 flair 0.29170")
    return "\n".join(lines) + "\n"


class Verdicts(unittest.TestCase):
    def test_carries_needs_the_margin_the_interval_and_separated_seeds(self):
        v = R.verdict
        up, down = [0.25, 0.26, 0.27], [0.19, 0.20, 0.21]
        self.assertEqual(v(s(0.06, 0.04, 0.08), up, down), "carries")
        self.assertEqual(v(s(0.03, 0.001, 0.05), up, down), "carries")  # at the margin, as stage 187's
        self.assertEqual(v(s(0.0299, 0.01, 0.05), up, down), "part")
        self.assertEqual(v(s(0.06, 0.0, 0.08), up, down), "part")  # the interval must be above 0
        self.assertEqual(v(s(0.06, 0.04, 0.08), [0.25, 0.26, 0.205], down), "part")  # one seed below another's
        self.assertEqual(v(s(0.06, 0.04, 0.08), [0.25, 0.26, 0.21], down), "part")  # a tie is not above
        self.assertEqual(v(s(0.06, 0.04, 0.08), [0.25, 0.26], down), "carries")  # two seeds (1/10)
        self.assertEqual(v(s(0.06, 0.04, 0.08), [], down), "part")

    def test_none_is_stage_187s_level(self):
        v = R.verdict
        self.assertEqual(v(s(0.01, -0.02, 0.03), [0.2], [0.2]), "none")  # boundaries included
        self.assertEqual(v(s(-0.01, -0.03, 0.02), [0.2], [0.2]), "none")
        self.assertEqual(v(s(0.011, -0.01, 0.03), [0.2], [0.2]), "part")
        self.assertEqual(v(s(0.005, -0.031, 0.02), [0.2], [0.2]), "part")  # the interval is too wide

    def test_reverses_is_the_mirror(self):
        v = R.verdict
        low, high = [0.18, 0.19, 0.20], [0.22, 0.23, 0.24]
        self.assertEqual(v(s(-0.05, -0.07, -0.03), low, high), "reverses")
        self.assertEqual(v(s(-0.05, -0.07, -0.03), [0.18, 0.19, 0.23], high), "part")
        self.assertEqual(v(s(-0.05, -0.07, 0.001), low, high), "part")


class Reading(unittest.TestCase):
    @staticmethod
    def verdicts(**kw):
        out = {p: {t: "part" for t in R.TABLES} for p in R.PIECES}
        out.update(kw)
        return out

    def test_a_named_piece_brings_its_consequence(self):
        both = {"whole": "carries", "own": "carries"}
        r = R.reading(self.verdicts(net=both))
        self.assertEqual(r["named"], ["net"])
        self.assertTrue(r["lines"][0].startswith("the network: InfoNCE on a layout-keeping encoder"))
        r = R.reading(self.verdicts(loss=both))
        self.assertIn("Fix: a split code", r["lines"][0])
        r = R.reading(self.verdicts(loss=both, pipe=both))
        self.assertEqual(r["named"], ["loss", "pipe"])
        self.assertTrue(r["lines"][1].startswith("the pipeline: C's pipeline costs"))

    def test_no_piece_named_is_spread(self):
        r = R.reading(self.verdicts(net={"whole": "part", "own": "carries"}, loss={"whole": "none", "own": "none"}))
        self.assertEqual(r["named"], [])
        self.assertTrue(r["lines"][0].startswith("no piece named: the gap is spread"))
        self.assertIn("the network carries on the own table only (described)", r["lines"])

    def test_a_reversal_on_both_tables_is_described(self):
        r = R.reading(self.verdicts(net={"whole": "carries", "own": "carries"},
                                    pipe={"whole": "reverses", "own": "reverses"}))
        self.assertEqual(r["named"], ["net"])
        self.assertIn("the pipeline reverses on both tables (described)", r["lines"])


class ArmStats(unittest.TestCase):
    @staticmethod
    def stand_in(n_measures=14, n_boot=40):
        rng = np.random.default_rng(0)
        r2, boot, r2h, booth = {}, {}, {}, {}
        for side in ("c512", "E512", "P512", "ae512", "U512", "P512_10k"):
            for seed in R.SEEDS:
                label = f"{side}_s{seed}"
                for v in R.VIEWS:
                    r2.setdefault(label, {})[v] = {"kernel": rng.normal(0.2, 0.05, n_measures),
                                                   "linear": rng.normal(0.1, 0.05, n_measures)}
                    r2h.setdefault(label, {})[v] = {"kernel": rng.normal(0.18, 0.05, n_measures)}
                    boot[(label, v)] = rng.normal(0.2, 0.05, (n_boot, n_measures))
                    booth[(label, v)] = rng.normal(0.18, 0.05, (n_boot, n_measures))
        return r2, boot, r2h, booth, rng.random(n_measures) > 0.3

    def test_equals_stage_228s_arm_stats(self):
        import remedies228 as R228

        r2, boot, r2h, booth, readable = self.stand_in()
        ours = R.arm_stats(r2, boot, r2h, booth, readable)
        kept = (R228.ANATOMY, R228.ANATOMY_REFS)
        try:
            R228.ANATOMY, R228.ANATOMY_REFS = ("c512", "E512", "P512", "ae512"), ("c512", "E512", "P512")
            theirs = R228.arm_stats(r2, boot, r2h, booth, readable)
        finally:
            R228.ANATOMY, R228.ANATOMY_REFS = kept
        for x in ("c512", "E512", "P512", "ae512"):
            self.assertEqual(ours["M"][x], theirs["M"][x])
        for name, (x, y) in R.PIECES.items():
            self.assertEqual(ours["pieces"][name], theirs["delta"][f"{x}-{y}"])
        self.assertEqual(ours["G"], theirs["delta"]["ae512-c512"])
        self.assertEqual(ours["readable"], theirs["readable"])

    def test_pieces_add_up_to_the_gap_and_seeds_are_their_own_mean(self):
        r2, boot, r2h, booth, readable = self.stand_in()
        out = R.arm_stats(r2, boot, r2h, booth, readable)
        for split in R.SPLITS:
            total = sum(out["pieces"][p][split]["point"] for p in R.PIECES)
            self.assertAlmostEqual(total, out["G"][split]["point"], places=12)
        manual = np.mean([r2h["E512_s1"][v]["kernel"] for v in R.VIEWS], axis=0)[readable].mean()
        self.assertAlmostEqual(out["seeds"]["E512_s1"]["heldout"], manual, places=12)
        self.assertIn("P512_10k-P512", out["described"])
        self.assertIn("E512-U512", out["described"])
        self.assertNotIn("P512_best-P512", out["described"])  # not loaded: skipped, not an error
        self.assertEqual(sorted(out["M"]), sorted(["c512", "E512", "P512", "ae512", "U512", "P512_10k"]))

    def test_rules_read_arm_stats_own_output(self):
        r2, boot, r2h, booth, readable = self.stand_in()
        an = {"subjects": {"train": 710, "heldout": 272}, "measures": 14}
        for t in R.TABLES:
            an[t] = R.arm_stats(r2, boot, r2h, booth, readable)
        sc = {"loaded": sorted(r2), "missing": [], "anatomy": an}
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "score.json").write_text(json.dumps(sc))
            Path(tmp, "finals.txt").write_text(finals_text())
            v = R.rules(Path(tmp, "score.json"), Path(tmp, "finals.txt"), Path(tmp, "rules.txt"))
        self.assertFalse(v["gates"]["R"])  # random stand-ins do not reproduce stage 187
        self.assertTrue(all(v["gates"]["T"].values()))
        self.assertTrue(all(v["gates"]["L"].values()))


class Rules(unittest.TestCase):
    def run_rules(self, sc, finals=None):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "score.json").write_text(json.dumps(sc))
            Path(tmp, "finals.txt").write_text(finals_text() if finals is None else finals)
            v = R.rules(Path(tmp, "score.json"), Path(tmp, "finals.txt"), Path(tmp, "rules.txt"))
            text = Path(tmp, "rules.txt").read_text()
            saved = json.loads(Path(tmp, "rules.json").read_text())
        self.assertEqual(saved["reading"], v["reading"])
        return v, text

    def test_the_network_named(self):
        v, text = self.run_rules(fake_score())
        self.assertTrue(v["gates"]["R"])
        self.assertEqual(v["pieces"]["net"]["whole"]["verdict"], "carries")
        self.assertEqual(v["pieces"]["net"]["own"]["verdict"], "carries")
        self.assertEqual(v["pieces"]["loss"]["whole"]["verdict"], "none")
        self.assertEqual(v["reading"]["named"], ["net"])
        self.assertIn("READING: THE NETWORK", text)
        self.assertIn("Δ_net = M(E512) − M(c512), whole: +0.0532", text)
        self.assertIn("G = M(ae512) − M(c512), held out: whole +0.0586", text)
        self.assertIn("ae96_u512_s1: best validation loss T1 0.24050 FLAIR 0.29170", text)
        self.assertIn("gpu Tesla V100-SXM2-32GB", text)
        self.assertIn("best held-out reconstruction at step 14000", text)

    def test_spread(self):
        arms = {"whole": {"E512": 0.2018, "P512": 0.2218}, "own": {"E512": 0.1404, "P512": 0.1624}}
        v, text = self.run_rules(fake_score(arms))
        self.assertEqual({v["pieces"][p][t]["verdict"] for p in R.PIECES for t in R.TABLES}, {"part"})
        self.assertEqual(v["reading"]["named"], [])
        self.assertIn("READING: NO PIECE NAMED (THE GAP IS SPREAD)", text)

    def test_seed_noise_blocks_a_piece(self):
        v, _ = self.run_rules(fake_score(spread=0.04))
        self.assertEqual(v["pieces"]["net"]["whole"]["verdict"], "part")
        self.assertEqual(v["reading"]["named"], [])

    def test_gate_r(self):
        v, text = self.run_rules(fake_score(refs={"own": {"ae512": 0.1870}}))
        self.assertFalse(v["gates"]["R"])
        self.assertIn("NOT READ: a gate fails", text)
        self.assertEqual(v["reading"]["named"], [])
        v, _ = self.run_rules(fake_score(refs={"own": {"ae512": 0.1865}}))  # within .002
        self.assertTrue(v["gates"]["R"])

    def test_gate_t(self):
        v, _ = self.run_rules(fake_score(drop=("P512_s1", "P512_s2")))
        self.assertFalse(v["gates"]["T"]["P512"])
        self.assertIn("not read", v["reading"]["lines"][0])
        v, text = self.run_rules(fake_score(drop=("P512_s2",)))
        self.assertTrue(v["gates"]["T"]["P512"])
        self.assertIn("with two seeds in P512", text)

    def test_gate_l(self):
        v, text = self.run_rules(fake_score(), finals_text(p_last=0.373))
        self.assertEqual(v["gates"]["L"], {"E512": True, "P512": False})
        self.assertIn("s42 training reconstruction 0.744 → 0.373", text)
        v, _ = self.run_rules(fake_score(), finals_text(p_last=0.372))
        self.assertTrue(all(v["gates"]["L"].values()))  # at most half: 0.372 = 0.744 / 2
        v, _ = self.run_rules(fake_score(), finals_text(e_last=3.2))
        self.assertFalse(v["gates"]["L"]["E512"])
        v, _ = self.run_rules(fake_score(), finals_text(skip=("E512",)))
        self.assertFalse(v["gates"]["L"]["E512"])  # no logs: not read
        v, _ = self.run_rules(fake_score(drop=("P512_s2",)), finals_text())
        self.assertEqual(sorted(v["gates"]["L_detail"]["P512"]), sorted(R.RUN_NAME["P512"].format(s_) for s_ in (42, 1)))


class Logs(unittest.TestCase):
    def test_finals_of_reads_the_trainer_lines(self):
        finals = R.finals_of(finals_text())
        rec = finals[R.RUN_NAME["P512"].format(42)]
        self.assertEqual(rec[0]["recon"], 0.745)
        self.assertEqual(rec[50]["train"], {"global": 12.0, "recon": 0.744})
        self.assertEqual(rec[20000]["train"], {"global": 9.0, "recon": 0.3})
        self.assertEqual(rec["best_step"], 14000)
        self.assertEqual(rec["gpu"], "Tesla V100-SXM2-32GB, 32768 MiB")
        rec = finals[R.RUN_NAME["E512"].format(2)]
        self.assertEqual(rec[20000]["top1_new"], 0.97)
        self.assertEqual(rec[50]["train"], {"global": 6.2})
        self.assertEqual(finals["ae96_u512_s2"]["ae_validation"], {"t1": 0.2405, "flair": 0.2917})

    def test_trainer_formats(self):
        """The line formats as stage 228's warm.py prints them (its f-strings, copied)."""
        step, keep, per = 20000, {"global": 3.2104, "recon": 0.0041}, 1.2
        line = f"step {step:5d} " + " ".join(f"{k} {v:.3f}" for k, v in keep.items()) + " " f"{per:.2f}s/step"
        self.assertEqual(R.TRAIN_LOSS.match(line)[1], "20000")
        line = f"step {0:5d} held-out reconstruction loss {0.0123456:.5f}"
        self.assertEqual(R.RECON.match(line)[2], "0.01235")
        line = (f"step {0:5d} val top-1 {0.125:.3f} (train {0.094:.3f}) top-1@32 {0.125:.3f} | GAP top-1 {0.172:.3f} | "
                f"held-out loss {10.775:.3f} | rank T1 3.1")
        self.assertEqual(R.TOP1.match(line).groups(), ("0", "0.125", "0.094", "10.775"))
        warm = (HERE.parent / "stage228" / "warm.py").read_text()
        self.assertIn('print(f"step {step:5d} held-out reconstruction loss {row[\'heldout_recon\']:.5f}"', warm)
        self.assertIn('f"{(time.time() - start) / step:.2f}s/step"', warm)


class WidthTrend(unittest.TestCase):
    def test_reads_stage_222_and_187(self):
        lines = R.width_trend()
        self.assertEqual(len(lines), 3)
        self.assertIn("E − C, InfoNCE on the autoencoder's encoder against C (the network): whole held out -0.0276", lines[0])
        self.assertIn("own held out +0.0178", lines[0])
        self.assertIn("A − C, reconstruction alone on C's network", lines[1])
        self.assertIn("ae20 − c20 (the gap at 20 units; points): whole held out -0.0059", lines[2])
        self.assertIn("own held out -0.0067", lines[2])
        self.assertEqual(R.width_trend(Path("/nonexistent")), [])


class Paths(unittest.TestCase):
    def test_references_are_stage_187s_files(self):
        import width as W

        root = Path("/adni")
        ns = argparse.Namespace(exports20="x", ae20="x", exports150=str(root / "stage150"), ae_wide=str(root / "stage175"))
        theirs = W.code_paths(ns)
        ours = R.paths(root)
        for seed in R.SEEDS:
            self.assertEqual(str(ours[f"c512_s{seed}"]), theirs[W.label("c", 512, seed)])
            self.assertEqual(str(ours[f"ae512_s{seed}"]), theirs[W.label("ae", 512, seed)])
        self.assertEqual(ours["ae512_untrained_s1"], root / "stage175/ae96_u512_s1/untrained.npz")

    def test_run_names_match_the_job(self):
        job = (HERE / "job_train.sh").read_text()
        self.assertIn("RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_${TAG}_s$SEED", job)
        tags = dict(re.findall(r"^\s+([EP])\) EXTRA=\(.*?\); TAG=(\w+) ;;", job, flags=re.M))
        self.assertEqual(tags, {"E": "aeenc", "P": "aerecon"})
        self.assertEqual({R.TAGS["E512"], R.TAGS["P512"]}, set(tags.values()))
        ours = R.paths(Path("/adni"))
        self.assertEqual(ours["E512_s42"], Path("/adni/stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s42.npz"))
        self.assertEqual(ours["P512_best_s2"], Path(
            "/adni/stage251/exports_best/adni_n4_96_codebatch_predict0_c512_20k_j3_aerecon_s2_best.npz"))
        self.assertEqual(ours["U512_s1"], Path(
            "/adni/stage251/exports_untrained/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s1_untrained.npz"))
        self.assertIn("--content-units 512", job)
        self.assertIn("stage228/warm.py", job)
        self.assertEqual(R.side_of("P512_best_s42"), "P512_best")
        self.assertEqual(R.side_of("ae512_untrained_s1"), "ae512_untrained")


if __name__ == "__main__":
    unittest.main()
