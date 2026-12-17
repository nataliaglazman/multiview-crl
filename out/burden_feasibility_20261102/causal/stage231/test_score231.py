"""Tests for stage 231's score231.py. Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage231:\
out/burden_feasibility_20261102/causal/stage187:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
python -m unittest out/burden_feasibility_20261102/causal/stage231/test_score231.py
"""

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import incremental209 as I9  # noqa: E402
import score231 as M  # noqa: E402
import subfields208 as S8  # noqa: E402

assert all(Path(m.__file__).resolve().parent == HERE for m in (I9, M, S8))


class Copies(unittest.TestCase):
    def test_stage_209s_modules_are_unchanged(self):
        for name, want in (("incremental209.py", "4c6585a134c4"), ("subfields208.py", "107333f0ee06")):
            self.assertEqual(hashlib.sha256((HERE / name).read_bytes()).hexdigest()[:12], want)


def gains_like(rng, k=14, b=50, shift=0.0):
    gain = {f"{g}_s{s}": {v: {"kernel": rng.normal(size=k) * .01 + shift} for v in S8.VIEWS}
            for g in ("C2", "C1", "A2", "A1") for s in S8.SEEDS}
    boot = {(lab, v): rng.normal(size=(b, k)) * .01 + shift for lab in gain for v in S8.VIEWS}
    return gain, boot


class Statistics(unittest.TestCase):
    def test_width_differences(self):
        rng = np.random.default_rng(0)
        g, b = gains_like(rng)
        w = M.width_differences(g, b, copy.deepcopy(g), copy.deepcopy(b), 14)
        self.assertEqual(set(w), {"C2", "C1", "A2", "A1"})
        self.assertTrue(all(abs(v["point"]) < 1e-12 and abs(v["lo"]) < 1e-12 for v in w.values()))
        g2 = {lab: {v: {"kernel": x[v]["kernel"] + .02} for v in S8.VIEWS} for lab, x in g.items()}
        b2 = {key: x + .02 for key, x in b.items()}
        w = M.width_differences(g2, b2, g, b, 14)
        self.assertTrue(all(abs(v["point"] - .02) < 1e-9 and v["lo"] > .019 for v in w.values()))

    def test_reading(self):
        self.assertIn("and the 1 mm-only content is part of it", M.reading("adds", "unresolved", "carries"))
        self.assertEqual(M.reading("adds nothing detectable", "adds", "does not"),
                         "width gives the codes room for MTL anatomy finer than FreeSurfer's table")
        self.assertEqual(M.reading("adds nothing detectable", "adds nothing detectable", "does not"),
                         "width does not change stage 209's answer")
        self.assertEqual(M.reading("adds nothing detectable", "adds nothing detectable", "carries"),
                         "described as it comes")
        self.assertEqual(M.reading("unresolved", "adds nothing detectable", "does not"), "described as it comes")

    def test_gate_a(self):
        s = lambda x: {"point": x, "lo": x - .01, "hi": x + .01}  # noqa: E731
        old = {"subfields": {"M": {g: s(-.005) for g in ("C2", "C1", "A2", "A1")}, "P": s(.01)}}
        new = {"subfields_20": copy.deepcopy(old["subfields"])}
        self.assertTrue(M.gate_a(new, old)[0])
        new["subfields_20"]["M"]["A1"]["point"] += .0004
        self.assertTrue(M.gate_a(new, old)[0])
        new["subfields_20"]["P"]["point"] += .001
        ok, diffs = M.gate_a(new, old)
        self.assertFalse(ok)
        self.assertAlmostEqual(diffs["P"], .001)


def write_exports(root, n_tr=150, n_he=70, seed=0, shuffle_one=False):
    rng = np.random.default_rng(seed)
    ids = np.array([f"{i % 900:03d}_S_{3000 + i}" for i in range(n_tr + n_he)])
    c = rng.normal(size=(n_tr + n_he, 5))
    for groups, units in ((M.GROUPS64, 64), (M.GROUPS20, 20)):
        for g, pattern in groups.items():
            for s in S8.SEEDS:
                path = Path(root) / pattern.format(s)
                path.parent.mkdir(parents=True, exist_ok=True)
                z = np.stack([np.tanh(c @ rng.normal(size=(5, units))) + 0.3 * rng.normal(size=(n_tr + n_he, units))
                              for _ in S8.VIEWS])
                own = ids.copy()
                if shuffle_one and units == 64 and g == "C1" and s == 2:
                    own[[0, 1]] = own[[1, 0]]
                np.savez(path, ids_train=own[:n_tr], ids_val=own[n_tr:n_tr + 40], ids_test=own[n_tr + 40:],
                         code_train=z[:, :n_tr], code_val=z[:, n_tr:n_tr + 40], code_test=z[:, n_tr + 40:])
    return ids, c


def write_csv(path, rows):
    import csv

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stand_in(tmp, ids, c):
    rng = np.random.default_rng(1)
    tables = Path(tmp) / "tables"
    tables.mkdir()
    rows = []
    for i, s in enumerate(ids):
        r = {"PTID": s, "EXAMDATE": "2020-01-10", "IMAGEUID_T1": "", "ICV": 1.4e6, "T2_QC_L": 3, "T2_QC_R": 3}
        r.update({f"{k}_VOL": float(np.exp(6 + 0.1 * c[i, j % 5] + 0.05 * rng.normal()))
                  for j, k in enumerate(S8.SUBFIELDS)})
        rows.append(r)
    write_csv(tables / S8.ASHS_FILE, rows)
    write_csv(tables / S8.TAU_FILE, [{"PTID": s, "PHC_SCANDATE": "2020-01-20", "PHC_TRACER": "FTP",
                                      "PHC_QC_IMAGE": "1", "CTX_ENTORHINAL_SUVR": float(np.exp(0.2 + 0.1 * c[i, 0])),
                                      "META_TEMPORAL_SUVR": 1.2} for i, s in enumerate(ids[:150])])
    table = {s: np.concatenate([c[i, :2], rng.normal(size=4)]) for i, s in enumerate(ids)}  # the table sees 2 of 5
    acq = {s: np.eye(3)[i % 3] for i, s in enumerate(ids)}
    args = type("A", (), {"adni": tmp, "tables": str(tables), "anchors": "a", "freesurfer": "f", "manifest": "m"})()
    return args, table, acq


class Score(unittest.TestCase):
    def run_score(self, tmp, shuffle_one=False):
        ids, c = write_exports(tmp, shuffle_one=shuffle_one)
        args, table, acq = stand_in(tmp, ids, c)
        out = Path(tmp) / "score.json"
        with patch.object(S8, "bank_scans", return_value={s: ("2020-01-10", None) for s in ids}), \
                patch.object(S8, "covariates", return_value=(table, acq)), patch.object(M, "MIN_SUBJECTS", 100):
            M.score(out, args)
        return ids, out

    def test_score_end_to_end_writes_aggregates_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids, out = self.run_score(tmp)
            text = out.read_text()
            self.assertFalse(any(s in text for s in ids))
            sc = json.loads(text)
            self.assertTrue(sc["gate_I"] and sc["gate_S"] and sc["gate_B"])
            self.assertEqual({u for k, u in sc["units"].items() if M.NARROW not in k}, {64})
            self.assertEqual({u for k, u in sc["units"].items() if M.NARROW in k}, {20})
            for key in ("subfields", "subfields_20"):
                self.assertEqual(len(sc[key]["base_r2"]), 14)
                self.assertGreater(sc[key]["M"]["C2"]["point"], 0.05)  # the codes hold the latents the table lacks
                self.assertIn("P", sc[key])
            self.assertEqual(set(sc["W"]), {"C2", "C1", "A2", "A1"})
            self.assertIn("tau", sc)
            self.assertIn("alone", sc)

    def test_gate_i_refuses_a_code_in_another_subject_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as e:
                self.run_score(tmp, shuffle_one=True)
            self.assertIn("subjects differ", str(e.exception))


class Simulation(unittest.TestCase):
    def test_codes_are_64_wide_and_power_raises_g_and_p(self):
        reps, y, table = I9.sim_data(np.random.default_rng(3), n=200, units=M.UNITS, own=M.OWN)
        self.assertEqual(reps["C1_s42"][3].shape[2], 64)
        self.assertEqual(reps["J_s42"][3].shape[2], 256)
        with patch.object(I9, "SIM_N", 400), patch.object(I9, "SIM_TRAIN", 290):
            null = M.sim_run(4, alone=True)
            p = M.sim_run(4, fine_1mm=0.10)
            g = M.sim_run(4, fine_all=0.10)
        self.assertEqual(set(null["alone"]), {"C2", "C1"})
        self.assertGreater(p["P"]["point"], null["P"]["point"] + 0.03)
        self.assertGreater(g["G"]["C2"]["point"], null["G"]["C2"]["point"] + 0.03)


class Rules(unittest.TestCase):
    def test_rules_read_and_gates(self):
        s = lambda x: {"point": x, "lo": x - .004, "hi": x + .004}  # noqa: E731

        def row(gv, pv, f1=0.0, fa=0.0):
            return {"fine_1mm": f1, "fine_all": fa, "base": .38, "G": {"C2": s(gv), "C1": s(gv)},
                    "G_seed": {"C2": {"a": gv, "b": gv, "c": gv}, "C1": {"a": gv, "b": gv, "c": gv}}, "P": s(pv)}
        null = [row(-0.03 + 0.0002 * i, 0.0001 * i) for i in range(60)]
        sim = {"n": 778, "units": 64, "own": 19, "null": null,
               "power": [row(.05, .05, f1=p) for p in I9.POWER_P for _ in range(20)]
               + [row(.05, 0, fa=I9.POWER_G) for _ in range(20)]}
        sim["margins"] = I9.margins(null)
        sim["power_summary"] = I9.power_summary(sim)
        groups = ("C2", "C1", "A2", "A1")
        st = {"M": {g: s(-.04) for g in groups}, "M_seed": {g: {"a": -.04, "b": -.04, "c": -.04} for g in groups},
              "P": s(.001), "P_seed": {"42": .001, "1": .001, "2": .001}, "delta_F": s(0), "D": {"2mm": s(0), "1mm": s(0)},
              "per_target": {g: [0.0] * 14 for g in groups}, "base_r2": [.4] * 14, "base_mean": .4}
        sc = {"subjects": {"n": 778}, "gate_I": True, "gate_S": True, "gate_B": True, "subfields": st,
              "subfields_20": copy.deepcopy(st), "W": {g: s(0) for g in groups}}
        old = {"subfields": copy.deepcopy(st)}
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name, obj in (("sim", sim), ("score", sc), ("old", old)):
                paths[name] = Path(tmp) / f"{name}.json"
                paths[name].write_text(json.dumps(obj))
            with patch("builtins.print"):
                r = M.rules(paths["score"], paths["sim"], paths["old"])
            self.assertEqual(r["reading"], "width does not change stage 209's answer")
            old["subfields"]["P"]["point"] = .01
            paths["old"].write_text(json.dumps(old))
            with patch("builtins.print"):
                r = M.rules(paths["score"], paths["sim"], paths["old"])
            self.assertIsNone(r["reading"])
            self.assertFalse(r["gate_A"]["passes"])
            sim["units"] = 20
            paths["sim"].write_text(json.dumps(sim))
            with patch("builtins.print"):
                r = M.rules(paths["score"], paths["sim"], paths["old"])
            self.assertIsNone(r["reading"])


if __name__ == "__main__":
    unittest.main()
