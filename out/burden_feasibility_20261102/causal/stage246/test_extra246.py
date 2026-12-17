"""Tests of stage 246's selection, gate P's draw, the digest and the correlation, on a synthetic AMIGO tree (tiny
NIfTI files with set voxel sizes); the chain's paths and its stopping rules with stand-in tools that refuse a path
that does not resolve from their own folder, as niftyreg does (17 Dec: relative paths made every scan fail). The chain
and the bank step are checked end to end on real scans by hand (NOTES)."""

import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

import extra246 as X


def nifti(path, zooms, shape=(4, 4, 4)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.diag([*zooms[:3], 1.0]))
    img.header.set_zooms(zooms)
    nib.save(img, str(path))


def session(root, folder, sub, ses, files):
    for name, zooms in files.items():
        shape = (4, 4, 4, 2) if len(zooms) == 4 else (4, 4, 4)
        nifti(root / folder / "rawdata" / sub / ses / "anat" / f"{sub}_{ses}_{name}.nii.gz", zooms, shape)


THREE_D = (1.0, 1.0, 1.2)
THICK = (0.9, 0.9, 5.0)


class Labels(unittest.TestCase):
    def test_session_order(self):
        self.assertLess(X.session_order("ADNI_MRI", "ses-M06"), X.session_order("ADNI_MRI", "ses-M12"))
        self.assertLess(X.session_order("ADNI_MRI", "ses-M96"), X.session_order("ADNI_MRI", "ses-M108"))
        self.assertLess(X.session_order("ADNI3", "ses-20171231"), X.session_order("ADNI3", "ses-2018-01-01"))
        self.assertIsNone(X.session_order("ADNI3", "ses-2018-0101"))
        self.assertLess(X.session_order("SABRE", "ses-v2"), X.session_order("SABRE", "ses-v3"))
        order = ["ses-PREFU12", "ses-PREBL00", "ses-PREEN00", "ses-PREFU03"]
        self.assertEqual(sorted(order, key=lambda s: X.session_order("PREVENTAD", s)),
                         ["ses-PREEN00", "ses-PREBL00", "ses-PREFU03", "ses-PREFU12"])
        self.assertEqual(X.session_order("POPPY", "ses-1")[0], 1)
        self.assertIsNone(X.session_order("EPAD", "ses-baseline"))

    def test_roster_number(self):
        self.assertEqual(X.roster_number("ADNI_MRI", "sub-ADNI002S0295"), 295)
        self.assertEqual(X.roster_number("ADNI3", "sub-6009"), 6009)
        self.assertEqual(X.roster_number("ADNI2_Baseline", "sub-0295"), 295)
        self.assertIsNone(X.roster_number("ADNI3", "sub-ADNIx"))

    def test_kinds(self):
        t1, flair = X.KINDS["t1"], X.KINDS["flair"]
        for name in ("a_T1w.nii.gz", "a_desc-I1_T1.nii.gz", "a_space-T1_T1.nii.gz", "a_MPRAGE.nii.gz", "a_T1.nii"):
            self.assertTrue(t1.search(name), name)
        for name in ("a_T1SE.nii.gz", "a_T2.nii.gz", "a_FLAIR.nii.gz", "a_T1w.json"):
            self.assertFalse(t1.search(name), name)
        self.assertTrue(flair.search("a_acq-3D_FLAIR.nii.gz"))
        self.assertFalse(flair.search("a_FLAIR.json"))


class Select(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "AMIGO"
        r = self.root
        # ADNI: 295 is in the manifest; 1001 in ADNI3 (no 3D FLAIR) and ADNI_MRI (3D at M12, thick at M00);
        # 1002 in ADNI3 and ADNI2_Baseline; 1003 with a 4D T1, in ADNI3 only. ADNI3 is not used (correction 2).
        session(r, "ADNI3", "sub-0295", "ses-2018-01-01", {"desc-I10_T1": THREE_D, "desc-I11_FLAIR": THREE_D})
        session(r, "ADNI3", "sub-1001", "ses-2018-01-01", {"desc-I20_T1": THREE_D, "desc-I21_FLAIR": THICK})
        session(r, "ADNI_MRI", "sub-ADNI002S1001", "ses-M00", {"T1w": THREE_D, "FLAIR": THICK})
        session(r, "ADNI_MRI", "sub-ADNI002S1001", "ses-M12", {"T1w": THREE_D, "FLAIR": THREE_D})
        session(r, "ADNI3", "sub-1002", "ses-20190505", {"desc-I30_T1": THREE_D, "desc-I31_FLAIR": THREE_D})
        session(r, "ADNI2_Baseline", "sub-1002", "ses-20120101", {"T1w": THREE_D, "FLAIR": THREE_D})
        session(r, "ADNI3", "sub-1003", "ses-20190505", {"desc-I40_T1": (1.0, 1.0, 1.0, 2.0),
                                                        "desc-I41_FLAIR": THREE_D})
        # Cohorts: SABRE MPRAGE before T1 by name, T1SE ignored; v3 not taken when v2 qualifies.
        session(r, "SABRE", "sub-S1", "ses-v2", {"T1": THREE_D, "MPRAGE": THREE_D, "T1SE": THREE_D, "FLAIR": THREE_D})
        session(r, "SABRE", "sub-S1", "ses-v3", {"T1": THREE_D, "FLAIR": THREE_D})
        session(r, "SABRE", "sub-S2", "ses-v2", {"T1SE": THREE_D, "FLAIR": THREE_D})
        session(r, "EPAD", "sub-E1", "ses-01", {"T1w": THREE_D, "FLAIR": THREE_D})
        session(r, "PREVENTAD", "sub-P1", "ses-PREBL00", {"space-T1_T1": THREE_D, "FLAIR": THREE_D})
        session(r, "PREVENTAD", "sub-P1", "ses-PREEN00", {"space-T1_T1": THREE_D, "FLAIR": THICK})
        session(r, "POPPY", "sub-Q1", "ses-1", {"T1w": THREE_D, "acq-2D_FLAIR": THICK, "acq-3D_FLAIR": THREE_D})
        # 25 bank training people whose visit-1 scans are in ADNI3 (gate P's first source, withdrawn by correction 2).
        self.manifest = Path(self.tmp.name) / "manifest.csv"
        self.visit1 = Path(self.tmp.name) / "visit1.csv"
        with open(self.manifest, "w", newline="") as m, open(self.visit1, "w", newline="") as v:
            mw = csv.DictWriter(m, fieldnames=("subject", "split", "row", "excluded"))
            vw = csv.DictWriter(v, fieldnames=("subject", "view", "image"))
            mw.writeheader()
            vw.writeheader()
            mw.writerow({"subject": "002_S_0295", "split": "val", "row": 0, "excluded": 0})
            for k in range(25):
                rid = 2000 + k
                subject = f"003_S_{rid}"
                mw.writerow({"subject": subject, "split": "train", "row": k, "excluded": 0})
                vw.writerow({"subject": subject, "view": "t1", "image": f"I{5000 + k}"})
                vw.writerow({"subject": subject, "view": "flair", "image": f"I{6000 + k}"})
                session(r, "ADNI3", f"sub-{rid}", "ses-2018-02-02",
                        {f"desc-I{5000 + k}_T1": THREE_D, f"desc-I{6000 + k}_FLAIR": THREE_D})
            mw.writerow({"subject": "003_S_2999", "split": "train", "row": -1, "excluded": 1})

    def tearDown(self):
        self.tmp.cleanup()

    def run_select(self):
        out = Path(self.tmp.name) / "out"
        X.select(out, self.root, self.manifest, self.visit1)
        return X.read_selection(out), out

    def test_people(self):
        rows, _ = self.run_select()
        extra = {(r["folder"], r["sub"]): r for r in rows if r["purpose"] == "extra"}
        self.assertEqual(set(extra), {("ADNI2_Baseline", "sub-1002"), ("ADNI_MRI", "sub-ADNI002S1001"),
                                      ("SABRE", "sub-S1"), ("EPAD", "sub-E1"), ("PREVENTAD", "sub-P1"),
                                      ("POPPY", "sub-Q1")})
        self.assertEqual(extra[("ADNI_MRI", "sub-ADNI002S1001")]["ses"], "ses-M12")
        self.assertTrue(extra[("SABRE", "sub-S1")]["t1"].endswith("_MPRAGE.nii.gz"))
        self.assertEqual(extra[("SABRE", "sub-S1")]["ses"], "ses-v2")
        self.assertEqual(extra[("PREVENTAD", "sub-P1")]["ses"], "ses-PREBL00")
        self.assertTrue(extra[("POPPY", "sub-Q1")]["flair"].endswith("_acq-3D_FLAIR.nii.gz"))
        self.assertEqual(extra[("ADNI2_Baseline", "sub-1002")]["rid"], "1002")
        self.assertEqual(extra[("ADNI2_Baseline", "sub-1002")]["ses"], "ses-20120101")

    def test_adni3_unused(self):
        rows, out = self.run_select()
        self.assertFalse([r for r in rows if r["purpose"] == "gate_p" or r["folder"] == "ADNI3"])
        counts = json.loads((out / "selection_counts.json").read_text())
        self.assertEqual(counts[f"ADNI3: people not used, {X.UNUSABLE['ADNI3']}"], 29)
        self.assertEqual(counts["ADNI_MRI: chosen"], 1)
        self.assertEqual(counts["ADNI2_Baseline: chosen"], 1)
        self.assertNotIn("candidate not 3D", counts)
        self.assertNotIn("sub-", json.dumps(counts))


class Quaternion(unittest.TestCase):
    def test_imprecise_header(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "q.nii.gz"
            img = nib.Nifti1Image(np.arange(64, dtype=np.float32).reshape(4, 4, 4), np.eye(4))
            img.header.set_qform(np.eye(4), code=1)
            img.header.set_sform(np.eye(4), code=0)
            nib.save(img, str(path))
            raw = nib.load(str(path))
            hdr = raw.header.copy()
            b = np.float32(np.sqrt((1 + 7e-7) / 3))
            hdr["quatern_b"], hdr["quatern_c"], hdr["quatern_d"] = b, b, b
            nib.save(nib.Nifti1Image(np.asanyarray(raw.dataobj), None, hdr), str(path))
            with self.assertRaises(ValueError):
                nib.load(str(path)).affine
            side, three, imprecise = X.header(path)
            self.assertEqual((side, three, imprecise), (1.0, True, True))
            out = Path(d) / "ras.nii.gz"
            self.assertTrue(X.save_canonical(path, out))
            self.assertEqual(nib.load(str(out)).shape, (4, 4, 4))
            self.assertEqual(nib.Nifti1Header.quaternion_threshold, nib.Nifti1Header().quaternion_threshold)
            plain = Path(d) / "plain.nii.gz"
            nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), str(plain))
            self.assertFalse(X.save_canonical(plain, Path(d) / "plain_ras.nii.gz"))
            self.assertEqual(X.header(plain), (1.0, True, False))


class Numbers(unittest.TestCase):
    def test_brain_corr(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(6, 6, 6))
        a[:2] = 0
        b = a + 0.1 * rng.normal(size=a.shape)
        b[:, :1] = 0
        both = (a != 0) & (b != 0)
        self.assertAlmostEqual(X.brain_corr(a, b), np.corrcoef(a[both], b[both])[0, 1])

    def test_digest(self):
        with tempfile.TemporaryDirectory() as d:
            for i, name in enumerate(X.ARRAYS):
                np.save(Path(d) / name, np.full((3, 2), i, dtype=np.float16))
            rows, combined, shas = X.bank_digest(d)
            self.assertEqual(rows, 3)
            self.assertEqual(len(combined), 64)
            np.save(Path(d) / X.ARRAYS[1], np.zeros((4, 2), dtype=np.float16))
            with self.assertRaises(SystemExit):
                X.bank_digest(d)

    def test_gates_without_gate_p(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            (out / "bank").mkdir(parents=True)
            for i, name in enumerate(X.ARRAYS):
                np.save(out / "bank" / name, np.full((2, 3), i, dtype=np.float16))
            with open(out / "bank" / "manifest.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=("key", "folder", "rid", "row"))
                w.writeheader()
                w.writerow({"key": "a", "folder": "SABRE", "rid": "", "row": 0})
                w.writerow({"key": "b", "folder": "ADNI_MRI", "rid": 1001, "row": 1})
                w.writerow({"key": "c", "folder": "EPAD", "rid": "", "row": -1})
            manifest = Path(d) / "manifest.csv"
            manifest.write_text("subject,split,row,excluded\n002_S_0295,train,0,0\n")
            with contextlib.redirect_stdout(io.StringIO()):
                X.gates(out, Path(d) / "reference", manifest)
            report = json.loads((out / "gates.json").read_text())
            self.assertEqual((report["P"]["built"], report["P"]["pass"]), (False, False))
            e = report["E"]
            self.assertEqual((e["rows"], e["adni_rows"], e["adni_in_manifest"], e["pass"]), (2, 1, 0, True))
            self.assertEqual(e["cohort_rows"]["SABRE"], 1)


class GateP(unittest.TestCase):
    """Correction 3: gate P's people drawn from the bank's training people with both visit-1 scans listed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.manifest, self.visit1, self.out = d / "manifest.csv", d / "visit1.csv", d / "out"
        with open(self.manifest, "w", newline="") as m, open(self.visit1, "w", newline="") as v:
            mw = csv.DictWriter(m, fieldnames=("subject", "split", "row", "excluded"))
            vw = csv.DictWriter(v, fieldnames=("subject", "view", "image"))
            mw.writeheader()
            vw.writeheader()
            for k in range(30):  # 0-24 training with both views; 25-27 training with a T1 only; 28-29 held out
                subject = f"003_S_{2000 + k}"
                split = "val" if k >= 28 else "train"
                mw.writerow({"subject": subject, "split": split, "row": k, "excluded": 0})
                vw.writerow({"subject": subject, "view": "t1", "image": f"I{5000 + k}"})
                if not 25 <= k <= 27:
                    vw.writerow({"subject": subject, "view": "flair", "image": f"I{6000 + k}"})
            mw.writerow({"subject": "003_S_2999", "split": "train", "row": -1, "excluded": 1})
            vw.writerow({"subject": "003_S_2999", "view": "t1", "image": "I7000"})
            vw.writerow({"subject": "003_S_2999", "view": "flair", "image": "I7001"})

    def tearDown(self):
        self.tmp.cleanup()

    def draw(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            X.gate_p_draw(self.out, self.manifest, self.visit1, "adni/stage246/gate_p_raw")
        return X.read_selection(self.out, X.GATE_P_SELECTION), buf.getvalue()

    def test_draw(self):
        rows, text = self.draw()
        self.assertEqual(len(rows), X.GATE_P_N)
        self.assertEqual(len({r["sub"] for r in rows}), X.GATE_P_N)
        for r in rows:
            k = int(r["sub"].split("_")[-1]) - 2000
            self.assertTrue(0 <= k <= 24, r["sub"])
            self.assertEqual((r["purpose"], r["folder"], r["ses"], int(r["bank_row"])), ("gate_p", "visit1", "visit1", k))
            self.assertEqual(r["t1"], f"adni/stage246/gate_p_raw/{r['sub']}/t1.nii")
            self.assertEqual(r["flair"], f"adni/stage246/gate_p_raw/{r['sub']}/flair.nii")
        self.assertIn("31 people listed with visit-1 scans; 25 of them bank training people (kept rows)", text)
        self.assertNotRegex(text, r"[0-9]{3}_S_[0-9]{4}")
        again, _ = self.draw()
        self.assertEqual(again, rows)
        self.assertFalse((self.out / "selection.csv").exists())

    def test_too_few(self):
        X.GATE_P_N, saved = 26, X.GATE_P_N
        try:
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                X.gate_p_draw(self.out, self.manifest, self.visit1, "raw")
        finally:
            X.GATE_P_N = saved

    def test_tag_and_bank_counts(self):
        self.assertEqual((X.tag_of("selection.csv"), X.tag_of(X.GATE_P_SELECTION)), ("", "_gate_p"))
        self.draw()
        (self.out / "bank_counts.json").write_text(json.dumps({"extra": {"kept": 7}}))
        saved = X.build
        X.build = lambda out, purpose, folder, reference, workers, selection: {"purpose": purpose, "folder": folder,
                                                                              "selection": selection}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                X.bank(self.out, "reference", 2, X.GATE_P_SELECTION)
        finally:
            X.build = saved
        counts = json.loads((self.out / "bank_counts.json").read_text())
        self.assertEqual(counts["extra"], {"kept": 7})
        self.assertEqual(counts["gate_p"], {"purpose": "gate_p", "folder": "gate_p", "selection": X.GATE_P_SELECTION})

    def test_criterion(self):
        """Correction 4: a person the QC rule drops is counted; a chain loss, a swapped row or too few people fail."""
        rows, _ = self.draw()
        ref = Path(self.tmp.name) / "reference"
        ref.mkdir()
        rng = np.random.default_rng(4)
        bank = {v: rng.normal(size=(30, 4, 4, 4)).astype(np.float16) for v in ("t1", "flair")}
        for v in bank:
            np.save(ref / f"train_{v}.npy", bank[v])

        def gate(qc=(), chain=(), swap=False, keep=None):
            gp = self.out / "gate_p"
            gp.mkdir(exist_ok=True)
            table, kept = [], []
            for k, r in enumerate(rows):
                if k in chain or (keep is not None and k >= keep):
                    continue
                lost = k in qc
                table.append({"key": r["sub"], "folder": "visit1", "rid": r["rid"], "bank_row": r["bank_row"],
                              "row": -1 if lost else len(kept), "excluded": int(lost),
                              "reason": "mask Dice 0.877 < 0.9" if lost else "", "mask_dice": 0.877 if lost else 0.97})
                if not lost:
                    kept.append(int(r["bank_row"]))
            with open(gp / "manifest.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
            for v in bank:
                x = bank[v][kept].astype(np.float32) + 0.05 * rng.normal(size=(len(kept), 4, 4, 4))
                if swap:
                    x[[0, 1]] = x[[1, 0]]
                np.save(gp / f"train_{v}.npy", x.astype(np.float16))
            return X.gate_p(self.out, ref)

        p = gate(qc={3})
        self.assertEqual((p["people"], p["drawn"], p["lost_chain"], p["lost_qc"], p["lost_qc_dice"]),
                         (19, 20, 0, 1, [0.877]))
        self.assertEqual((p["t1"]["own_best"], p["flair"]["own_best"], p["pass"]), (19, 19, True))
        self.assertTrue(gate()["pass"])
        chain = gate(chain={5})
        self.assertEqual((chain["lost_chain"], chain["pass"]), (1, False))
        self.assertFalse(gate(qc={3}, swap=True)["pass"])
        few = gate(qc=set(range(1, 20)))
        self.assertEqual((few["people"], few["lost_qc"], few["pass"]), (1, 19, False))


TOOL = """#!{python}
import os, sys
from pathlib import Path
name, args = Path(sys.argv[0]).name, sys.argv[1:]
def opt(flag):
    return args[args.index(flag) + 1]
def need(p):
    if not Path(p).is_file():
        sys.exit(f"{{name}}: cannot read {{p}} from {{os.getcwd()}}")
    if "bad" in Path(p).name and name == os.environ.get("FAIL_ON_BAD"):
        sys.exit(f"{{name}}: refused {{p}}")
def make(p):
    if not Path(p).parent.is_dir():
        sys.exit(f"{{name}}: no folder for {{p}} from {{os.getcwd()}}")
    Path(p).write_bytes(b"x")
if os.environ.get("FAIL_TOOL") == name:
    sys.exit(f"{{name}}: told to fail")
if name == "reg_aladin":
    need(opt("-flo")); need(opt("-ref")); make(opt("-aff")); make(opt("-res"))
elif name == "reg_resample":
    need(opt("-flo")); need(opt("-ref")); need(opt("-trans")); make(opt("-res"))
elif name == "bet":
    need(args[0]); make(args[1] + ".nii.gz")
else:
    need(opt("-i")); make(opt("-o")); make(opt("-m"))
"""


class ChainPaths(unittest.TestCase):
    """chain() as the job runs it: relative OUT, template and scan paths from the repository's folder; the tools run in
    each scan's temporary folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        tools = root / "tools"
        (tools / "fsl" / "bin").mkdir(parents=True)
        for path in (tools / "reg_aladin", tools / "reg_resample", tools / "fsl" / "bin" / "bet",
                     tools / "mri_synthstrip"):
            path.write_text(TOOL.format(python=sys.executable))
            path.chmod(0o755)
        self.saved = {k: os.environ.get(k) for k in ("PATH", "FSLDIR", "FAIL_TOOL", "FAIL_ON_BAD")}
        os.environ["PATH"] = f"{tools}{os.pathsep}{os.environ['PATH']}"
        os.environ["FSLDIR"] = str(tools / "fsl")
        self.synthstrip, X.SYNTHSTRIP = X.SYNTHSTRIP, (sys.executable, str(tools / "mri_synthstrip"))
        self.early = X.EARLY_SCANS
        self.cwd = os.getcwd()
        os.chdir(root)
        nifti(Path("repo/adni/stage246/template.nii"), (1.0, 1.0, 1.0))
        rows = []
        for i, name in enumerate(("p1", "bad2", "bad3", "p4")):
            files = {}
            for view, kind in (("t1", "T1w"), ("flair", "FLAIR")):
                files[view] = f"amigo/SABRE/sub-{name}/ses-v2/anat/sub-{name}_ses-v2_{kind}.nii.gz"
                nifti(Path(files[view]), THREE_D)
            rows.append({"purpose": "extra", "folder": "SABRE", "sub": f"sub-{name}", "ses": "ses-v2", "rid": str(i),
                         "t1": files["t1"], "flair": files["flair"], "t1_side": "1.2", "flair_side": "1.2",
                         "bank_row": ""})
        Path("repo/adni/stage246/extra").mkdir(parents=True)
        with open("repo/adni/stage246/extra/selection.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=X.COLUMNS)
            w.writeheader()
            w.writerows(rows)

    def tearDown(self):
        os.chdir(self.cwd)
        X.SYNTHSTRIP, X.EARLY_SCANS = self.synthstrip, self.early
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def run_chain(self, template="repo/adni/stage246/template.nii"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = X.chain("repo/adni/stage246/extra", 0, 1, 2, template)
        return code, buf.getvalue()

    def test_relative_paths(self):
        code, text = self.run_chain()
        self.assertEqual(code, 0, text)
        self.assertIn("self-test (the whole chain on the template): done", text)
        self.assertIn("CHAIN DONE 0", text)
        out = Path("repo/adni/stage246/extra")
        for name in ("p1", "bad2", "bad3", "p4"):
            for view, kind in (("t1", "T1w"), ("t2", "FLAIR")):
                folder = out / "chain" / "SABRE" / f"sub-{name}" / "ses-v2" / view
                self.assertEqual(sorted(p.name for p in folder.iterdir()),
                                 sorted(X.finals(f"sub-{name}_ses-v2_{kind}")))
        self.assertEqual(sorted(p.name for p in (out / "logs" / "selftest_0" / "t1").iterdir()),
                         sorted(X.finals("template")))
        self.assertEqual((out / "logs" / "chain_failures_0.tsv").read_text(), "")
        self.assertEqual(list(out.rglob(".tmp_*")), [])
        code, text = self.run_chain()  # a rerun skips the finished scans
        self.assertEqual(code, 0, text)
        self.assertIn("('extra', 'skipped'): 8", text)

    def test_gate_p_selection(self):
        rows = []
        for name in ("003_S_2001", "003_S_2002"):
            for view in ("t1", "flair"):
                nifti(Path(f"repo/adni/stage246/gate_p_raw/{name}/{view}.nii"), THREE_D)
            rows.append({"purpose": "gate_p", "folder": "visit1", "sub": name, "ses": "visit1", "rid": name[-4:],
                         "t1": f"repo/adni/stage246/gate_p_raw/{name}/t1.nii",
                         "flair": f"repo/adni/stage246/gate_p_raw/{name}/flair.nii", "t1_side": "", "flair_side": "",
                         "bank_row": "1"})
        out = Path("repo/adni/stage246/extra")
        with open(out / X.GATE_P_SELECTION, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=X.COLUMNS)
            w.writeheader()
            w.writerows(rows)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = X.chain(str(out), 0, 1, 2, "repo/adni/stage246/template.nii", X.GATE_P_SELECTION)
        text = buf.getvalue()
        self.assertEqual(code, 0, text)
        self.assertIn("shard 0 of 1: 2 people, 4 scans", text)
        for name in ("003_S_2001", "003_S_2002"):
            for view, stem in (("t1", "t1"), ("t2", "flair")):
                folder = out / "chain" / "visit1" / name / "visit1" / view
                self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted(X.finals(stem)))
        self.assertEqual((out / "logs" / "chain_failures_gate_p_0.tsv").read_text(), "")
        self.assertTrue((out / "logs" / "selftest_gate_p_0" / "t1").is_dir())
        self.assertFalse((out / "logs" / "chain_failures_0.tsv").exists())
        self.assertFalse((out / "logs" / "selftest_0").exists())
        self.assertFalse((out / "chain" / "SABRE").exists())
        self.assertEqual([X.item_of(out, r) is not None for r in X.read_selection(out, X.GATE_P_SELECTION)],
                         [True, True])

    def test_failed_share(self):
        os.environ["FAIL_ON_BAD"] = "reg_aladin"
        code, text = self.run_chain()
        self.assertEqual(code, 1, text)
        self.assertIn("CHAIN FAILED 0: 4 of 8 scans failed (more than 5%)", text)
        lines = Path("repo/adni/stage246/extra/logs/chain_failures_0.tsv").read_text().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(all(line.endswith("failed: reg_aladin exit 1") for line in lines))

    def test_early_stop(self):
        os.environ["FAIL_TOOL"] = "reg_resample"
        X.EARLY_SCANS = 2
        with contextlib.redirect_stdout(io.StringIO()):
            ok = X.self_test(Path("repo/adni/stage246/extra"), Path("repo/adni/stage246/template.nii"), 0)
        self.assertFalse(ok)
        os.environ.pop("FAIL_TOOL")
        os.environ["FAIL_ON_BAD"] = "bet"
        X.EARLY_SCANS = 6  # scans in order: p1 (2 pass), bad2, bad3 (4 fail)
        code, text = self.run_chain()
        self.assertEqual(code, 1, text)
        self.assertIn("CHAIN FAILED 0: 4 of the first 6 scans failed; stopping the shard", text)

    def test_self_test_and_template(self):
        os.environ["FAIL_TOOL"] = "mri_synthstrip"
        code, text = self.run_chain()
        self.assertEqual(code, 1, text)
        self.assertIn("self-test (the whole chain on the template): failed: synthstrip exit 1", text)
        self.assertIn("mri_synthstrip: told to fail", text)
        self.assertIn("CHAIN FAILED 0: the self-test failed", text)
        self.assertFalse(Path("repo/adni/stage246/extra/logs/chain_failures_0.tsv").exists())
        os.environ.pop("FAIL_TOOL")
        code, text = self.run_chain("repo/adni/stage246/nowhere.nii")
        self.assertEqual(code, 1, text)
        self.assertIn("CHAIN FAILED 0: no template at", text)


if __name__ == "__main__":
    unittest.main()
