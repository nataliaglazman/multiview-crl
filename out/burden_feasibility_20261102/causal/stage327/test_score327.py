"""Stage 327: score327.py on made-up codes whose answer is known. The people are real rows of the PC's FreeSurfer table under
invented names, their second visits later rows of the same person, so real changes are followed; no scan is read. A code holds
what lasts and what changes in amounts set per arm and checkpoint."""

import csv
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "stage319"), str(HERE.parent / "stage251"), str(HERE.parent / "stage187"), str(ROOT),
                str(ROOT.parents[1] / "out/regional_pilot_20261028/shim"), str(ROOT.parents[1])]
import adni_anchors as AA  # noqa: E402
import codes327 as C  # noqa: E402
import residual  # noqa: E402
import score319 as S319  # noqa: E402
import score327 as S  # noqa: E402
import shared_measures as SM  # noqa: E402

TABLE = Path.home() / "projects/siemens/data_adni/freesurfer.csv"
SPLITS = {"train": 170, "val": 50, "test": 40}
FAR, NEAR = 90, 60  # with two visits: the first of the far ones are in the training split
UNITS, HOLDS, SIZE = 48, 8, 24
C.STEPS, C.SEEDS = (1000, 1250, 1500), (42, 1)
S319.SEEDS = C.SEEDS
STOP = {"S": 1500, "F": 1250}


def people(n):
    """n people with two scans that pass every check, at least a year apart: their two rows and anchor values."""
    _, by_subject, columns = AA.freesurfer_rows(TABLE)
    regions, found = AA.thickness_regions(columns), []
    good = lambda r: not any(k.endswith("QC") and str(r[k]).strip().lower() == "fail" for k in r) and all(
        np.isfinite(v) for v in AA.anchors_of(r, regions).values())
    day = lambda r: date.fromisoformat(r["EXAMDATE"][:10])
    for person in sorted(by_subject):
        rows = sorted((r for r in by_subject[person] if r.get("EXAMDATE")), key=lambda r: r["EXAMDATE"])
        rows = [r for r in rows if good(r)]
        if len(rows) > 1 and (day(rows[-1]) - day(rows[0])).days > 365:
            found.append((rows[0], rows[-1]))
        if len(found) == n:
            return found, columns, regions
    raise SystemExit("not enough people")


def write(root, holds, seed=0, both=False, size=SIZE):
    """Everything score327.py opens. holds[arm][step] = (amount of what lasts, amount of what changes) in the code."""
    g = np.random.default_rng([327, seed])
    n = sum(SPLITS.values())
    found, columns, regions = people(n)
    names = [f"998_S_{i:04d}" for i in g.permutation(n)]
    with open(root / "freesurfer.csv", "w", newline="") as f, open(root / "anchors.csv", "w", newline="") as h, \
            open(root / "manifest.csv", "w", newline="") as m:
        w = csv.DictWriter(f, fieldnames=columns)
        a = csv.DictWriter(h, fieldnames=["subject", "fs_imageuid", "pair_gap_days", "t1_file", "flair_file", *AA.ANCHORS])
        b = csv.DictWriter(m, fieldnames=["subject", "excluded", "t1_file", "flair_file"])
        for x in (w, a, b):
            x.writeheader()
        for name, rows in zip(names, found):
            w.writerows({**r, "PTID": name} for r in rows)
            files = {"t1_file": f"{name}_t1.nii.gz", "flair_file": f"{name}_flair.nii.gz"}
            a.writerow({"subject": name, "fs_imageuid": rows[0]["IMAGEUID"], "pair_gap_days": 0, **files, **AA.anchors_of(rows[0], regions)})
            b.writerow({"subject": name, "excluded": 0, **files})
    cols = SM.measure_columns(columns)
    group = {r["measure"]: r["group"] for r in csv.DictReader(open(HERE / "rates.csv"))}
    table = np.array([[[np.log1p(float(r[c] or "nan")) if fam != "TA" else float(r[c] or "nan") for c, fam in cols] for r in rows] for rows in found])
    middle = np.nanmean(table[:, 0], 0)
    table = np.where(np.isfinite(table), table, middle)
    icv = np.log([[float(r[SM.ICV]) for r in rows] for rows in found]).mean(1)
    line = (icv - icv.mean()) @ (table[:, 0] - middle) / ((icv - icv.mean()) ** 2).sum()
    table = (table - middle - np.outer(icv - icv.mean(), line)[:, None]) / table[:, 0].std(0)
    parts = []
    for wanted in ("lasting", "changing"):
        z = table[:, :, [group.get(c) == wanted for c, _ in cols]]
        _, s, vt = np.linalg.svd(z[:, 0] - z[:, 0].mean(0), full_matrices=False)
        parts.append((z - z[:, 0].mean(0)) @ vt[:HOLDS].T / (s[0] / np.sqrt(n)) * 1.5)
    at, start = {}, 0
    for split, k in SPLITS.items():
        at[split], start = np.arange(start, start + k), start + k
    (root / "bank").mkdir()
    brain = np.ones((size,) * 3, bool)
    for key in ("t1", "flair"):  # the reader of stage 251 opens the scans too, for its image row
        scans = np.tensordot(np.c_[parts[0][:, 0], parts[1][:, 0]], np.repeat(np.repeat(np.repeat(
            g.standard_normal((2 * HOLDS, size // 4, size // 4, size // 4)), 4, 1), 4, 2), 4, 3), 1) + g.standard_normal((n, *(size,) * 3))
        scans = scans.astype(np.float16)
        train = np.stack([residual.standard(x.astype(np.float32), brain) for x in scans[at["train"]]])
        _, _, vt = np.linalg.svd(train - train.mean(0), full_matrices=False)
        np.savez(root / "bank" / f"basis_{key}.npz", mean=train.mean(0), basis=vt[:64].T)
        for split, i in at.items():
            np.save(root / "bank" / f"{split}_{key}.npy", scans[i])
    for split, i in at.items():
        np.save(root / "bank" / f"{split}_ids.npy", np.array([names[j] for j in i]))
    order = g.permutation(n)
    two = {"far": order[:FAR], "near": order[FAR : FAR + NEAR]}
    if both:
        two["near"][0] = two["far"][0]
    for k, who in two.items():
        (root / k).mkdir()
        with open(root / k / "people.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["subject", "fs_uid1", "fs_uid2", "scanner1", "scanner2"])
            w.writeheader()
            w.writerows({"subject": names[i], "fs_uid1": found[i][0]["IMAGEUID"], "fs_uid2": found[i][1]["IMAGEUID"],
                         "scanner1": "A" if i % 7 else "", "scanner2": "AB"[i % 4 == 0]} for i in who)
        keep = np.ones(len(who), bool)
        keep[:5] = False
        np.save(root / k / "keep.npy", keep)
    for k in ("codes", "exports", "curves"):
        (root / k).mkdir()
    paths = {}
    for run in C.SEEDS:
        for arm in C.ARMS:
            mix = [np.linalg.qr(g.standard_normal((UNITS, 2 * HOLDS)))[0].T for _ in range(2)]
            noise = 0.35 * g.standard_normal((2, 2, n, UNITS))
            for step in ((0,) if arm == "S" else ()) + C.STEPS:
                last, change = holds[arm][step]
                z = np.stack([np.concatenate([last * parts[0][:, v], change * parts[1][:, v]], 1) for v in range(2)])
                code = np.stack([[z[v] @ mix[m] + noise[m, v] for v in range(2)] for m in range(2)]).astype(np.float32)  # view, visit
                codes = {f"code_{s}": code[:, 0, i] for s, i in at.items()}
                codes |= {f"code_{k}{v + 1}": code[:, v, who] for k, who in two.items() for v in range(2)}
                np.savez(C.file_of(root / "codes", arm, run, step), **codes, done=np.array(True))
                if step == STOP[arm]:
                    name = f"{C.NAME.format(arm=arm, seed=run)}_step{step:05d}"
                    meta = json.dumps({"run": name, "step": step, "trained": True})
                    paths[f"{arm}_s{run}"] = str(root / "exports" / f"{name}.npz")
                    np.savez(paths[f"{arm}_s{run}"], **{f"code_{s}": code[:, 0, i] for s, i in at.items()}, meta=meta,
                             **{f"ids_{s}": np.array([names[j] for j in i]) for s, i in at.items()})
                    np.savez(root / "exports" / f"{name}_visits.npz", code_visit1=code[:, 0, two["far"]], code_visit2=code[:, 1, two["far"]],
                             subjects=np.array([names[i] for i in two["far"]]), meta=meta)
            (root / "curves" / f"{arm}_s{run}.json").write_text(json.dumps({"stop": STOP[arm]}))
    return paths, names, two, found


def arguments(root):
    return Namespace(out=str(root / "out"), codes=str(root / "codes"), bank2=str(root / "bank"), far=str(root / "far"), near=str(root / "near"),
                     anchors=str(root / "anchors.csv"), freesurfer=str(root / "freesurfer.csv"), manifest=str(root / "manifest.csv"),
                     rates=str(HERE / "rates.csv"), exports319=str(root / "exports"), curves319=str(root / "curves"),
                     score319=str(root / "score319.json"), visits=str(root / "far"))


def stage_319s_answer(a, paths):
    """What stage 319's own scorer says of the codes at the stops: M held out, and the change slopes."""
    first = np.load(next(iter(paths.values())))
    table = S.table(Path(a.far) / "people.csv")
    subjects, keep = np.array([p["subject"] for p in table]), np.load(Path(a.far) / "keep.npy")
    scored, others = keep & ~np.isin(subjects, first["ids_train"]), ~np.isin(first["ids_train"], subjects)
    fs = S319.freesurfer_by_uid(a.freesurfer)
    uid = {r["subject"]: r["fs_imageuid"] for r in S.table(a.anchors)}
    fit = [fs(uid.get(s, "")) for s in first["ids_train"][others]]
    both = [(fs(p["fs_uid1"]), fs(p["fs_uid2"])) for p in table]
    change = {}
    for key, path in paths.items():
        z, v = np.load(path), np.load(path.replace(".npz", "_visits.npz"))
        r = {k: z[k] for k in z.files if k.startswith("code")} | {k: v[k] for k in ("code_visit1", "code_visit2")}
        change[key] = S319.follow_change(r, None, others, fit, both, scored)
    slopes = {m: {arm: {"slope": float(np.mean([change[f"{arm}_s{s}"][m]["slope"] for s in C.SEEDS]))} for arm in C.ARMS} for m in S.CHANGES}
    import score251

    kept, stats = [], score251.arm_stats

    def spy(r2, boot, r2h, booth, readable):  # the reader's held-out R2 per measure, before it averages its readable ones
        kept.append(r2h)
        return stats(r2, boot, r2h, booth, readable)

    score251.arm_stats = spy
    try:
        S319.anatomy(a, paths)
    finally:
        score251.arm_stats = stats
    group = {r["measure"] for r in csv.DictReader(open(HERE / "rates.csv"))}
    those = np.array([n in group for n in S.G.names])
    held = {arm: np.median([np.mean([kept[0][f"{arm}_s{s}"][v]["kernel"] for v in ("T1", "FLAIR")], 0) for s in C.SEEDS], 0) for arm in C.ARMS}
    m = {arm: {"heldout": {"point": float(x[those].mean())}} for arm, x in held.items()}
    return {"anatomy": {"whole": {"M": m}}, "change (described)": slopes, "scored": int(scored.sum())}


def run(root, workers=3):
    a = arguments(root)
    sys.argv = ["score327.py", a.out, "--workers", str(workers)] + [
        x for k in ("codes", "bank2", "far", "near", "anchors", "freesurfer", "manifest", "rates", "exports319", "curves319", "score319")
        for x in (f"--{k}", getattr(a, k))]
    S.main()
    return np.load(Path(a.out) / "reads.npz"), json.loads((Path(a.out) / "gates.json").read_text())


EVEN = {"S": {0: (0.1, 0.1), 1000: (0.4, 0.4), 1250: (0.7, 0.7), 1500: (1.0, 1.0)},
        "F": {1000: (0.4, 0.2), 1250: (1.0, 0.3), 1500: (1.0, 0.3)}}


class Score(unittest.TestCase):
    def test_against_stage_319_and_a_planted_loss_of_what_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths, names, two, found = write(root, EVEN)
            a = arguments(root)
            S.set_up(a)
            old = stage_319s_answer(a, paths)
            (root / "score319.json").write_text(json.dumps(old))
            z, gates = run(root)
            text = (root / "out" / "gates.json").read_text()
            jobs = [str(j) for j in z["jobs"]]
            q = {str(k): i for i, k in enumerate(z["quantities"])}
            reads = z["reads"]
            self.assertEqual(reads.shape, (len(jobs), len(S.QUANTITIES), S.DRAWS + 1))
            self.assertTrue(np.isfinite(reads).all())
            for name in names:
                self.assertNotIn(name, text)
            # the checks against stage 319
            self.assertLess(gates["1 codes: largest relative difference from stage 319's at the stops"], 1e-6)
            for arm, (here, there) in gates["3 change slopes at the stops, here and in stage 319"].items():
                self.assertAlmostEqual(here, there, places=6, msg=arm)
            self.assertGreater(gates["4 new people's first visit prepared again, lowest correlation of its codes at a trained checkpoint"], 0.999)
            for arm, (here, there) in gates["2 anatomy M at the stops, here and in stage 319"].items():
                self.assertAlmostEqual(here, there, places=6, msg=arm)
            # who is read
            c = gates["people"]
            inside = np.isin([names[i] for i in two["far"]], np.load(root / "bank" / "train_ids.npy"))
            kept = np.arange(FAR) >= 5
            self.assertEqual(c["trained on by the arms"], int((inside & kept).sum()))
            self.assertEqual(c["followed, stage 319's people"], int((~inside & kept).sum()))
            self.assertEqual(c["followed, new people"], NEAR - 5)
            followed = [i for k, who in two.items() for j, i in enumerate(who) if j >= 5 and not (k == "far" and inside[j])]
            self.assertEqual(c["followed, same scanner"], sum(1 for i in followed if i % 7 and i % 4))
            untrained = sum(SPLITS.values()) - c["trained on by the arms"]  # the table needs every measure: a few people lack one
            self.assertTrue(untrained - 25 < c["read between people"] <= untrained)
            # the planted answer: F holds as much of what lasts, little of what changes
            at = lambda arm, k, name: np.mean([reads[jobs.index(f"{arm}_{s}_{k}"), q[name], 0] for s in C.SEEDS])
            last, change = at("F", 1250, "L") - at("S", 1500, "L"), at("F", 1250, "K") - at("S", 1500, "K")
            slope = np.mean([at("F", 1250, f"C {m}, everyone") - at("S", 1500, f"C {m}, everyone") for m in ("brain", "ventricle", "hippocampus", "wmh")])
            print(f"planted loss: L {last:+.3f}, K {change:+.3f}, C {slope:+.3f}; S at its stop: L {at('S', 1500, 'L'):.3f} K {at('S', 1500, 'K'):.3f}")
            self.assertLess(change, last - 0.03)
            self.assertLess(slope, -0.03)
            for k in ("L", "K"):  # S learns: every checkpoint reads more
                self.assertTrue(at("S", 0, k) < at("S", 1000, k) < at("S", 1250, k) < at("S", 1500, k), k)

    def test_a_person_in_both_banks_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, EVEN, both=True)
            (root / "score319.json").write_text("{}")
            with self.assertRaises(SystemExit) as stop:
                run(root)
            self.assertIn("both two-visit banks", str(stop.exception))


class Statistics(unittest.TestCase):
    def test_weighted_r2_and_slope_are_those_of_the_repeated_rows(self):
        g = np.random.default_rng(0)
        n = 60
        y, p = g.standard_normal((n, 4)), g.standard_normal((n, 4))
        p = 0.7 * y + 0.4 * p
        w = np.vstack([np.ones(n), g.multinomial(n, np.full(n, 1 / n), 5)]).astype(float)
        true = np.where(np.arange(n) % 7 == 0, np.nan, y[:, 0])
        got, slope = S.r2_of(y, p, w), S.slope_of(p[:, 0], true, w)
        for i, row in enumerate(w):
            k = np.repeat(np.arange(n), row.astype(int))
            np.testing.assert_allclose(got[i], 1 - ((y[k] - p[k]) ** 2).sum(0) / ((y[k] - y[k].mean(0)) ** 2).sum(0))
            k = k[np.isfinite(true[k])]
            np.testing.assert_allclose(slope[i], np.cov(p[k, 0], true[k])[0, 1] / true[k].var(ddof=1))


if __name__ == "__main__":
    unittest.main()
