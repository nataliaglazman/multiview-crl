"""adni_anchors.py (stage 105): scan identities, FreeSurfer matching, the anchors, subject groups, the readouts on toy
codes, and the rules.

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python -m unittest tests.test_adni_anchors
"""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import adni_anchors as AA
import numpy as np

REGIONS = ("ST24", "ST83")


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def series(root, subject, description, session, image):
    (Path(root) / subject / description / session / image).mkdir(parents=True, exist_ok=True)


def fs_row(**over):
    row = {
        "PTID": "002_S_0001",
        "IMAGEUID": "100",
        "EXAMDATE": "2022-07-01",
        "RUNDATE": "2023-01-01",
        "FSVER": "7.2.0",
        "PHASE": "ADNI3",
        "FIELD_STRENGTH": "3T",
        "OVERALLQC": "",
        "VENTQC": "",
        "HIPPOQC": "",
        "CWMQC": "",
        "TEMPQC": "",
        "ST10CV": "1500000",
        "ST154SV": "600000",
        "ST152SV": "400000",
        "ST37SV": "10000",
        "ST96SV": "9000",
        "ST30SV": "500",
        "ST89SV": "500",
        "ST29SV": "3500",
        "ST88SV": "3600",
        "ST128SV": "0",
        "ST147SV": "220000",
        "ST148SV": "200000",
        "ST24TA": "3.0",
        "ST24SA": "100",
        "ST83TA": "2.0",
        "ST83SA": "300",
    }
    row.update(over)
    return row


def write_fs(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Identity(unittest.TestCase):
    def test_description_match_dedupes_trees_and_skips_derived(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            s = "002_S_0001"
            touch(tmp / "reg" / s / "t1" / f"{s}_Accelerated_Sagittal_MPRAGE_MSV21_2_RAS.nii.gz")
            touch(tmp / "reg" / s / "t2" / f"{s}_Sagittal_3D_FLAIR_MSV22_3a_RAS.nii.gz")
            series(tmp / "raw1", s, "Accelerated_Sagittal_MPRAGE__MSV21_", "2022-07-01_13_11_36.0", "I100")
            series(tmp / "raw1", s, "T1_MUSE_segmentation", "2005-10-10_00_00_00.0", "I999")
            series(tmp / "raw1", s, "Sagittal_3D_FLAIR__MSV22_", "2022-07-01_13_20_00.0", "I101")
            series(tmp / "raw2", s, "Sagittal_3D_FLAIR__MSV22_", "2022-07-01_13_20_00.0", "I101")
            out = AA.scan_identity(s, tmp / "reg", [tmp / "raw1", tmp / "raw2"])
        self.assertEqual(out["t1"]["image_id"], "I100")
        self.assertEqual(out["t1"]["date"], "2022-07-01")
        self.assertEqual(out["t1"]["rule"], "description")
        self.assertEqual(out["flair"]["image_id"], "I101")

    def test_only_series_and_ambiguous_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            a, b = "002_S_0001", "002_S_0002"
            for s in (a, b):
                touch(tmp / "reg" / s / "t1" / f"{s}_MPRAGE_SENSE_301_RAS.nii.gz")
            series(tmp / "raw", a, "MPRAGE SENSE2", "2017-01-02_10_00_00.0", "I5")
            series(tmp / "raw", b, "MPRAGE", "2006-01-02_10_00_00.0", "I6")
            series(tmp / "raw", b, "Accelerated_Sagittal_MPRAGE", "2018-01-02_10_00_00.0", "I7")
            one = AA.scan_identity(a, tmp / "reg", [tmp / "raw"])
            two = AA.scan_identity(b, tmp / "reg", [tmp / "raw"])
        self.assertEqual((one["t1"]["image_id"], one["t1"]["rule"]), ("I5", "only date"))
        self.assertIsNone(two["t1"])
        self.assertIsNone(one["flair"])


class Matching(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "fs.csv"
        write_fs(
            path,
            [
                fs_row(RUNDATE="2022-01-01", ST10CV="1"),
                fs_row(RUNDATE="2023-06-01"),  # the same image, run later: this one stays
                fs_row(IMAGEUID="200", FSVER="6.0", EXAMDATE="2022-07-02"),  # FreeSurfer 6: left out
                fs_row(PTID="002_S_0002", IMAGEUID="300", EXAMDATE="2020-03-01"),
                fs_row(PTID="002_S_0002", IMAGEUID="301", EXAMDATE="2020-09-01"),
            ],
        )
        self.by_image, self.by_subject, self.columns = AA.freesurfer_rows(path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_seven_only_and_latest_run(self):
        self.assertEqual(sorted(self.by_image), [100, 300, 301])
        self.assertEqual(self.by_image[100]["RUNDATE"], "2023-06-01")
        self.assertEqual(AA.thickness_regions(self.columns), list(REGIONS))

    def test_image_then_date_then_none(self):
        t1 = {"image_id": "I100", "date": "2022-07-03"}
        row, rule, gap = AA.match("002_S_0001", t1, self.by_image, self.by_subject)
        self.assertEqual((row["IMAGEUID"], rule, gap), ("100", "image", -2))
        row, rule, gap = AA.match(
            "002_S_0002", {"image_id": "I999", "date": "2020-04-01"}, self.by_image, self.by_subject
        )
        self.assertEqual((row["IMAGEUID"], rule, gap), ("300", "date", -31))
        row, rule, gap = AA.match("002_S_0002", {"image_id": "", "date": "2021-06-01"}, self.by_image, self.by_subject)
        self.assertEqual((row, rule), (None, "none"))
        self.assertEqual(AA.match("002_S_0003", None, self.by_image, self.by_subject)[1], "no T1 series")

    def test_image_of_another_subject_is_not_a_match(self):
        row, rule, _ = AA.match(
            "002_S_0002", {"image_id": "I100", "date": "2010-01-01"}, self.by_image, self.by_subject
        )
        self.assertEqual((row, rule), (None, "none"))


class Anchors(unittest.TestCase):
    def test_values(self):
        a = AA.anchors_of(fs_row(), REGIONS)
        self.assertEqual(a["icv"], 1500000)
        self.assertEqual(a["brain"], 1000000)
        self.assertAlmostEqual(a["ventricle"], math.log(20000))
        self.assertEqual(a["hippocampus"], 7100)
        self.assertAlmostEqual(a["thickness"], (3.0 * 100 + 2.0 * 300) / 400)
        self.assertEqual(a["wmh"], 0.0)  # no hypointensities is a value, not a gap
        self.assertAlmostEqual(a["asymmetry"], 20000 / 420000)

    def test_qc_and_gaps(self):
        a = AA.anchors_of(fs_row(VENTQC="Fail", TEMPQC="Fail"), REGIONS)
        self.assertTrue(math.isnan(a["ventricle"]) and math.isnan(a["thickness"]) and math.isnan(a["asymmetry"]))
        self.assertFalse(math.isnan(a["hippocampus"]))
        self.assertTrue(all(math.isnan(v) for v in AA.anchors_of(fs_row(OVERALLQC="Fail"), REGIONS).values()))
        a = AA.anchors_of(fs_row(ST83TA="", ST29SV="-1"), REGIONS)
        self.assertTrue(math.isnan(a["thickness"]) and math.isnan(a["hippocampus"]))
        self.assertFalse(math.isnan(a["brain"]))


class Table(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            s = "002_S_0001"
            touch(tmp / "reg" / s / "t1" / f"{s}_Accelerated_Sagittal_MPRAGE_2_RAS.nii.gz")
            touch(tmp / "reg" / s / "t2" / f"{s}_Sagittal_3D_FLAIR_3_RAS.nii.gz")
            series(tmp / "raw", s, "Accelerated_Sagittal_MPRAGE", "2022-07-01_10_00_00.0", "I100")
            series(tmp / "raw", s, "Sagittal_3D_FLAIR", "2022-08-15_10_00_00.0", "I101")
            write_fs(tmp / "fs.csv", [fs_row()])
            AA.table(tmp / "a.csv", tmp / "fs.csv", tmp / "reg", [tmp / "raw"])
            with open(tmp / "a.csv") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            (rows[0]["fs_match"], rows[0]["pair_gap_days"], rows[0]["t1_image_id"]), ("image", "45", "I100")
        )
        self.assertAlmostEqual(float(rows[0]["thickness"]), 2.25)


def toy_values(n, seed=0, missing=()):
    """subject -> seven anchors with icv driving the volumes, and some anchors missing for the listed subjects."""
    rng = np.random.default_rng(seed)
    values = {}
    for i in range(n):
        icv = rng.normal()
        own = rng.normal(size=6)
        values[f"{i:03d}_S_{i:04d}"] = np.concatenate([[icv], 0.8 * icv + own])
    for s, j in missing:
        values[s][j] = np.nan
    return values


class Groups(unittest.TestCase):
    def test_groups_share_subjects_and_adjust_on_training_rows(self):
        values = toy_values(120, missing=[("005_S_0005", 4), ("006_S_0006", 4), ("007_S_0007", 6)])
        ids = np.array(sorted(values))
        ids_train, ids_held = ids[:80], ids[80:]
        groups = AA.groups_of(values, ids_train, ids_held, lambda s: True)
        names = [g[0] for g in groups]
        self.assertEqual(
            names[0],
            [
                "icv",
                "brain",
                "raw:brain",
                "ventricle",
                "raw:ventricle",
                "hippocampus",
                "raw:hippocampus",
                "wmh",
                "raw:wmh",
            ],
        )
        self.assertIn(["thickness", "raw:thickness"], names)
        self.assertIn(["asymmetry", "raw:asymmetry"], names)
        thick = next(g for g in groups if g[0][0] == "thickness")
        self.assertEqual(len(thick[1]), 78)  # two training subjects lack thickness
        icv_train = np.stack([values[ids_train[i]][0] for i in groups[0][1]])
        brain = groups[0][3][:, 1]
        self.assertLess(abs(np.corrcoef(icv_train, brain)[0, 1]), 1e-8)
        self.assertGreater(abs(np.corrcoef(icv_train, groups[0][3][:, 2])[0, 1]), 0.5)

    def test_keep_filters_subjects(self):
        values = toy_values(50)
        ids = np.array(sorted(values))
        groups = AA.groups_of(values, ids[:30], ids[30:], lambda s: s.endswith(("0", "2", "4", "6", "8")))
        self.assertEqual(len(groups), 1)
        self.assertEqual((len(groups[0][1]), len(groups[0][2])), (15, 10))


def export(path, codes, ids, meta=None):
    """An adni_width-style export from (2, n, d) codes over the training, validation and test IDs."""
    arrays = {}
    for split in AA.SPLITS:
        arrays[f"code_{split}"] = codes[split].astype(np.float32)
        arrays[f"ids_{split}"] = np.asarray(ids[split])
    np.savez(path, **arrays, meta=json.dumps(meta or {}))


def chart(folder, parent, units, train, held, ids=None, step=None):
    """A chart file as adni_width.chart writes it; without ids, as it wrote them before the 3 Dec code audit."""
    meta = {"parent": parent, "units": units}
    extra = {}
    if ids is not None:
        meta["parent_step"] = step
        extra = {"ids_train": np.asarray(ids[0]), "ids_heldout": np.asarray(ids[1])}
    np.savez(folder / f"{parent}_u{units}.npz", code_train=train, code_heldout=held, **extra, meta=json.dumps(meta))


class ChartRows(unittest.TestCase):
    """representations(): a chart's rows are its parent's subjects in its parent's order (code audit, 3 Dec)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        rng = np.random.default_rng(4)
        n = {"train": 40, "val": 10, "test": 12}
        self.ids = {split: [f"{split}{i:03d}" for i in range(k)] for split, k in n.items()}
        codes = {split: rng.normal(size=(2, k, 6)) for split, k in n.items()}
        export(self.folder / "parent.npz", codes, self.ids, meta={"step": 20000})
        (self.folder / "charts").mkdir()
        self.train = codes["train"][:, :, :3]
        self.held = np.concatenate([codes["val"], codes["test"]], axis=1)[:, :, :3]
        self.held_ids = self.ids["val"] + self.ids["test"]

    def tearDown(self):
        self.tmp.cleanup()

    def load(self):
        return AA.representations({"parent": str(self.folder / "parent.npz")}, {}, [self.folder / "charts"], None)

    def write(self, ids=None, step=None):
        chart(self.folder / "charts", "parent", 3, self.train, self.held, ids, step)

    def test_its_parents_subjects_and_step_pass(self):
        self.write((self.ids["train"], self.held_ids), 20000)
        self.assertIn("parent_u3", self.load()[0])

    def test_reordered_rows_stop(self):
        swapped = self.ids["train"][1::-1] + self.ids["train"][2:]  # the first two training rows swapped
        self.write((swapped, self.held_ids), 20000)
        with self.assertRaises(SystemExit):
            self.load()
        self.write((self.ids["train"], self.ids["test"] + self.ids["val"]), 20000)  # test before validation
        with self.assertRaises(SystemExit):
            self.load()

    def test_a_chart_of_another_step_stops(self):
        self.write((self.ids["train"], self.held_ids), 18000)
        with self.assertRaises(SystemExit):
            self.load()

    def test_a_chart_without_ids_loads_and_is_named(self):
        self.write()
        with mock.patch("builtins.print") as said:
            reps, _ = self.load()
        self.assertIn("parent_u3", reps)
        self.assertIn("parent_u3.npz", " ".join(str(c) for c in said.call_args_list))


class Scoring(unittest.TestCase):
    """Toy codes: the parent carries every anchor, its good chart keeps them, its bad chart drops three, the floor is
    noise."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        rng = np.random.default_rng(3)
        n = {"train": 300, "val": 80, "test": 70}
        values, ids, codes, floor = {}, {}, {}, {}
        start = 0
        for split, k in n.items():
            ids[split] = [f"{(start + i) % 8:03d}_S_{start + i:04d}" for i in range(k)]
            start += k
        rows = []
        for split in AA.SPLITS:
            icv = rng.normal(size=n[split])
            own = rng.normal(size=(n[split], 6))
            anchors = np.column_stack([icv, 0.8 * icv[:, None] + own])
            for s, a in zip(ids[split], anchors):
                values[s] = a
            latent = np.column_stack([icv, own, rng.normal(size=(n[split], 3))])  # 10 dims, 7 of them anatomy
            codes[split] = np.stack([latent + 0.05 * rng.normal(size=latent.shape) for _ in range(2)])
            floor[split] = rng.normal(size=(2, n[split], 10))
            for s, a in zip(ids[split], anchors):
                gap = 10 if int(s[-4:]) % 9 else 200  # one subject in nine has views far apart
                rows.append({"subject": s, "pair_gap_days": gap, **{t: repr(float(v)) for t, v in zip(AA.ANCHORS, a)}})
        rows[5]["thickness"] = ""
        with open(tmp / "anchors.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["subject", "pair_gap_days", *AA.ANCHORS])
            writer.writeheader()
            writer.writerows(rows)
        export(tmp / "parent.npz", codes, ids)
        export(tmp / "floor.npz", floor, ids)
        (tmp / "charts").mkdir()
        held = np.concatenate([codes["val"], codes["test"]], axis=1)
        chart(tmp / "charts", "parent", 8, codes["train"][:, :, :8], held[:, :, :8])
        chart(tmp / "charts", "parent", 4, codes["train"][:, :, :4], held[:, :, :4])
        chart(tmp / "charts", "other", 4, codes["train"][:, :, :4], held[:, :, :4])  # no such code: skipped
        picks = {16: ("parent", 7)}
        cls.patches = [
            mock.patch.object(AA, "PICKS", picks),
            mock.patch.object(AA, "RULED", (16,)),
            mock.patch.object(AA, "READINGS", {"parent": 7}),
            mock.patch.object(AA, "BOOT", 200),
        ]
        for p in cls.patches:
            p.start()
        cls.out = tmp / "score.json"
        AA.score(
            cls.out,
            tmp / "anchors.csv",
            {"parent": str(tmp / "parent.npz")},
            {"parent": str(tmp / "floor.npz")},
            [tmp / "charts"],
            None,
        )
        cls.report = json.loads(cls.out.read_text())
        cls.ids = ids

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        cls.tmp.cleanup()

    def test_parent_reads_anchors_and_floor_does_not(self):
        r2 = self.report["r2"]["same_visit"]
        for t in AA.MAIN:
            for view in AA.VIEWS:
                self.assertGreater(r2["parent"][view]["kernel"][t]["r2"], 0.9, t)
                self.assertGreater(r2["parent"][view]["linear"][t]["r2"], 0.9, t)
                self.assertLess(r2["parent" + AA.UNTRAINED][view]["kernel"][t]["r2"], 0.2, t)

    def test_rules(self):
        verdict, counts = AA.h1(self.report)
        self.assertEqual((verdict, counts[16]["T1"]), ("works", 6))
        verdict, worst, _ = AA.h2(self.report)
        self.assertEqual(verdict, "works")
        self.assertLess(worst, 0.05)
        self.assertEqual(AA.anchor_width(self.report, "parent"), 8)
        drop = -self.report["versus"]["same_visit"]["parent_u4"]["T1"]["kernel"]["thickness"]["diff"]
        self.assertGreater(drop, 0.5)  # the 4-unit chart lost thickness's own part

    def test_subjects_and_skips(self):
        n = self.report["subjects"]
        self.assertEqual(n["all"]["icv"]["train"], 300)
        self.assertEqual(n["all"]["thickness"]["train"], 299)
        self.assertLess(n["same_visit"]["icv"]["train"], 300)
        self.assertNotIn("other_u4", self.report["representations"])
        self.assertNotIn("parent_u4", self.report["r2"]["all"])  # on every subject, only the named charts
        self.assertIn("parent_u8", self.report["r2"]["all"])

    def test_nothing_per_subject_leaves(self):
        text = self.out.read_text()
        for split in AA.SPLITS:
            for s in self.ids[split][:20]:
                self.assertNotIn(s, text)
        self.assertEqual(
            set(self.report), {"settings", "identity", "representations", "subjects", "r2", "versus", "site"}
        )

    def test_site_readout_runs_on_named_representations(self):
        sites = self.report["site"]["same_visit"]
        self.assertEqual(set(sites), {"parent", "parent" + AA.UNTRAINED, "parent_u8"})
        self.assertAlmostEqual(sites["parent"]["T1"]["chance"], 1 / 8)
        self.assertGreater(sites["parent"]["T1"]["heldout"], 100)

    def test_read_prints(self):
        with mock.patch("builtins.print") as printed:
            AA.read([self.out])
        text = "\n".join(" ".join(str(a) for a in c.args) for c in printed.call_args_list)
        self.assertIn("H1, training put anatomy in the code: WORKS", text)
        self.assertIn("H2, the method's chart keeps its parent's anatomy: WORKS", text)


class Rules(unittest.TestCase):
    def report(self, gains, drops):
        """A minimal report: the floor's versus (floor minus code) and the 16-unit chart's (chart minus parent)."""
        pick, k = AA.PICKS[16]

        def cell(value):
            return {v: {r: {t: {"diff": value} for t in AA.TARGETS} for r in AA.READOUTS} for v in AA.VIEWS}

        versus = {}
        for units, (p, kk) in AA.PICKS.items():
            row = cell(-0.3)
            for t, g in zip(AA.ADJUSTED, gains if units == 16 else [0.3] * 6):
                row["T1"]["kernel"][t]["diff"] = -g
            versus[p + AA.UNTRAINED] = row
            versus[f"{p}_u{kk + 1}"] = cell(0.0)
        versus[f"{pick}_u{k + 1}"]["FLAIR"]["kernel"]["hippocampus"]["diff"] = -drops
        return {"versus": {"same_visit": versus}}

    def test_h1_boundaries(self):
        self.assertEqual(AA.h1(self.report([0.10] * 4 + [0.0] * 2, 0))[0], "works")  # .10 counts
        self.assertEqual(AA.h1(self.report([0.10] * 3 + [0.0] * 3, 0))[0], "unresolved")
        self.assertEqual(AA.h1(self.report([0.10] * 2 + [0.099] * 4, 0))[0], "fails")

    def test_h2_boundaries(self):
        self.assertEqual(AA.h2(self.report([0.3] * 6, 0.05))[0], "works")
        self.assertEqual(AA.h2(self.report([0.3] * 6, 0.10))[0], "unresolved")
        self.assertEqual(AA.h2(self.report([0.3] * 6, 0.1001))[0], "fails")


class Sites(unittest.TestCase):
    def test_site_signal_beats_chance(self):
        rng = np.random.default_rng(0)
        sites = [f"{i % 5:03d}" for i in range(400)]
        centres = rng.normal(size=(5, 4)) * 3
        x = np.stack([centres[int(s)] for s in sites]) + rng.normal(size=(400, 4))
        out = AA.site_accuracy(x[:300], x[300:], sites[:300], sites[300:])
        self.assertGreater(out["balanced_accuracy"], 0.8)
        self.assertAlmostEqual(out["chance"], 0.2)
        noise = AA.site_accuracy(rng.normal(size=(300, 4)), rng.normal(size=(100, 4)), sites[:300], sites[300:])
        self.assertLess(noise["balanced_accuracy"], 0.45)

    def test_too_few_sites_is_not_read(self):
        rng = np.random.default_rng(1)
        sites = ["002"] * 30 + ["003"] * 5
        out = AA.site_accuracy(rng.normal(size=(35, 4)), rng.normal(size=(10, 4)), sites, ["002"] * 10)
        self.assertEqual((out["balanced_accuracy"], out["sites"]), (None, 1))


class Manifest(unittest.TestCase):
    def test_only_subjects_whose_scans_agree_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            table = [
                {
                    "subject": "002_S_0001",
                    "t1_file": "002_S_0001_MPRAGE_2_RAS.nii.gz",
                    "flair_file": "002_S_0001_Sagittal_3D_FLAIR_3_RAS.nii.gz",
                    "pair_gap_days": "0",
                },
                {
                    "subject": "002_S_0002",
                    "t1_file": "002_S_0002_MPRAGE_2_RAS.nii.gz",
                    "flair_file": "002_S_0002_Sagittal_3D_FLAIR_3_RAS.nii.gz",
                    "pair_gap_days": "400",
                },
                {
                    "subject": "002_S_0003",
                    "t1_file": "002_S_0003_MPRAGE_2_RAS.nii.gz",
                    "flair_file": "002_S_0003_Sagittal_3D_FLAIR_3_RAS.nii.gz",
                    "pair_gap_days": "0",
                },
            ]
            for row in table:
                row.update({a: "1.0" for a in AA.ANCHORS})
            with open(tmp / "a.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
            manifest = [
                {
                    "subject": "002_S_0001",
                    "excluded": "0",
                    "t1_file": "002_S_0001_MPRAGE_2_RAS_brain_stripped.nii.gz",
                    "flair_file": "002_S_0001_Sagittal_3D_FLAIR_3_RAS_brain_stripped.nii.gz",
                },
                {
                    "subject": "002_S_0002",
                    "excluded": "0",
                    "t1_file": "002_S_0002_MPRAGE_2_RAS_brain_stripped.nii.gz",
                    "flair_file": "002_S_0002_Sagittal_3D_FLAIR_4_RAS_brain_stripped.nii.gz",
                },  # another FLAIR series
                {"subject": "002_S_0004", "excluded": "0", "t1_file": "x.nii.gz", "flair_file": "y.nii.gz"},
                {"subject": "002_S_0003", "excluded": "1", "t1_file": "x.nii.gz", "flair_file": "y.nii.gz"},
            ]
            with open(tmp / "m.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
                writer.writeheader()
                writer.writerows(manifest)
            values, near, identity = AA.load_anchors(tmp / "a.csv", manifest=tmp / "m.csv")
        self.assertEqual(identity, {"same scans": 1, "other scans": 1, "not in the table": 1})
        self.assertEqual(sorted(values), ["002_S_0001", "002_S_0003"])  # excluded subjects are not checked
        self.assertEqual(near, {"002_S_0001", "002_S_0003"})


class Shapes(unittest.TestCase):
    def test_one_target_group_keeps_its_column(self):
        rng = np.random.default_rng(0)
        x_train, x_held = rng.normal(size=(60, 4)), rng.normal(size=(30, 4))
        y_train = x_train[:, :1] + 0.1 * rng.normal(size=(60, 1))  # icv alone in its group
        pred = AA.predict(x_train, x_held, y_train)
        for readout in AA.READOUTS:
            self.assertEqual(pred[readout].shape, (30, 1))
        y_held = x_held[:, :1]
        self.assertGreater(AA.r2(y_held, pred["linear"])[0], 0.8)
        self.assertEqual(AA.boot_r2(y_held, pred["kernel"], AA.boot_indices(30)[:10]).shape, (10, 1))

    def test_mismatched_shapes_raise(self):
        y = np.arange(6.0).reshape(6, 1)
        with self.assertRaises(ValueError):
            AA.r2(y, y[:, 0])
        with self.assertRaises(ValueError):
            AA.boot_r2(y, y[:, 0], AA.boot_indices(6)[:3])


class Calibration(unittest.TestCase):
    def test_batches_cover_every_row_and_never_leave_one(self):
        for n in (2, 31, 32, 33, 64, 960, 1121):
            batches = AA.calibration_batches(n)
            self.assertTrue(np.array_equal(np.concatenate(batches), np.arange(n)))
            self.assertLessEqual(max(map(len, batches)), 32)
            self.assertGreaterEqual(min(map(len, batches)), 2)
        self.assertEqual(len(AA.calibration_batches(1121)), 36)  # ADNI's training subjects: 31-32 per batch
        self.assertEqual([len(b) for b in AA.calibration_batches(960)], [32] * 30)  # causal_bundle's batching


if __name__ == "__main__":
    unittest.main()
