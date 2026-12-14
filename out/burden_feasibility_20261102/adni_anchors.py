"""Stage 105 (rules in HANDOFF section 6, written 1 Dec 2026 before any of its results): FreeSurfer anchors on ADNI.

Do ADNI's codes hold the anatomy FreeSurfer measures, beyond an untrained network, and does the method's chart keep it?
No label enters training or the charts: the anchors only score them, on held-out subjects.

    python adni_anchors.py table OUT.csv --freesurfer CSV --registered DIR --raw DIR...  # PC, no torch: the anchors
    python adni_anchors.py floor OUT_DIR RUN...   # GPU, beside the runs: each run's untrained twin, as adni_width exports
    python adni_anchors.py score OUT.json --anchors CSV --codes LABEL=EXPORT... [--floors LABEL=EXPORT...]
        [--charts DIR...] [--bank DIR] [--manifest CSV]   # CPU: R2 and site accuracy, aggregates only
    python adni_anchors.py read SCORE.json      # the rules, from the aggregates

table writes one row per registered subject: its T1's and FLAIR's raw series (LONI image ID and acquisition date, from
the download trees' SUBJECT/DESCRIPTION/DATE_TIME/IMAGE_ID folders; the registered file name gives the description,
which dcm2niix wrote with repeated underscores collapsed), the FreeSurfer 7 row (UCSFFSX7) with the T1's image ID, else
the subject's row nearest the T1's date within MATCH_DAYS, and the anchors:
    icv          ST10CV, intracranial volume
    brain        ST154SV + ST152SV, total grey matter plus cortical white matter
    ventricle    log(ST37SV + ST96SV + ST30SV + ST89SV), lateral and inferior lateral ventricles
    hippocampus  ST29SV + ST88SV
    thickness    mean cortical thickness: each aparc region's STxxTA weighted by its area STxxSA
    wmh          log(1 + ST128SV), white-matter hypointensities (FreeSurfer's T1 lesion volume)
    asymmetry    (ST147SV - ST148SV) / (ST147SV + ST148SV), left minus right cortical grey matter
Fail in OVERALLQC blanks every anchor; VENTQC ventricle; HIPPOQC hippocampus; CWMQC brain and wmh; TEMPQC, FRONTQC,
PARQC, INSULAQC or OCCQC thickness and asymmetry.

score reads the anchors from each view's code on the training subjects and scores R2 on the held-out ones (validation
plus test), by ridge (penalty per target by leave-one-out) and by panel_check.LooKernel (least squares, then RBF kernel
ridge on what it leaves). The main targets are icv and the other six residualized on icv by a line fitted on the
training subjects: anatomy beyond head size, the counterpart of the synthetic banks' own parts. The raw anchors are
described. Subjects: every anchor present and the two views acquired within SAME_VISIT days (described: every subject
with anchors). Floors are each run's untrained twin; charts are adni_width's saved chart codes; the image reference is
each view's 64 PCA scores on the bank's stored basis. score writes R2s, paired-bootstrap intervals, site accuracies and
counts: nothing per subject. Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102/stage90:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

MATCH_DAYS = 90  # a FreeSurfer exam this close to the T1's date stands in when no row has the T1's image ID
SAME_VISIT = 30  # the main subjects: T1 and FLAIR acquired at most this many days apart
ANCHORS = ("icv", "brain", "ventricle", "hippocampus", "thickness", "wmh", "asymmetry")
ADJUSTED = ANCHORS[1:]  # residualized on icv
TARGETS = ANCHORS + tuple(f"raw:{a}" for a in ADJUSTED)  # icv, the six adjusted, then the six as measured
MAIN = ANCHORS  # the rules read icv and the six adjusted
SYNTHETIC = {  # the synthetic bank's factor each anchor stands for (sulcal has none)
    "brain": "brain",
    "ventricle": "ventricle",
    "hippocampus": "temporal",
    "thickness": "thickness",
    "wmh": "burden",
    "asymmetry": "lr",
}
QC_BLANKS = {
    "VENTQC": ("ventricle",),
    "HIPPOQC": ("hippocampus",),
    "CWMQC": ("brain", "wmh"),
    "TEMPQC": ("thickness", "asymmetry"),
    "FRONTQC": ("thickness", "asymmetry"),
    "PARQC": ("thickness", "asymmetry"),
    "INSULAQC": ("thickness", "asymmetry"),
    "OCCQC": ("thickness", "asymmetry"),
}
SPLITS = ("train", "val", "test")
VIEWS = ("T1", "FLAIR")
READOUTS = ("linear", "kernel")
SUBSETS = ("same_visit", "all")
RIDGE_ALPHAS = np.logspace(-3, 3, 13)
BOOT = 1000
SITE_MIN = 10  # a site enters the site readout with at least this many training subjects
GAIN = 0.10  # H1: an adjusted anchor counts when the code reads it at least this much above its untrained twin
H1 = (4, 2)  # H1 works with at least the first of the six in every view of every pick, fails at or below the second
DROP = (0.05, 0.10)  # H2: works when every drop is at most the first, fails when any exceeds the second
WITHIN = 0.05  # H3 (described): the anchor width, the narrowest chart within this of its parent everywhere
PICKS = {  # stage 90: each pass's cross-seed pick and its reading (k); the method's chart is k + 1 wide
    16: ("adni_codebatch_predict1_c16_20k_s2", 10),
    20: ("adni_codebatch_predict1_c20_20k_s42", 13),
    32: ("adni_codebatch_predict1_c32_20k_s1", 23),
}
READINGS = {  # stage 90's readings of every code (the worst-direction rule)
    "adni_codebatch_predict1_c16_20k_s2": 10,
    "adni_codebatch_predict1_c16_20k_s42": 9,
    "adni_codebatch_predict1_c16_20k_s1": 10,
    "adni_codebatch_predict1_c20_20k_s42": 13,
    "adni_codebatch_predict1_c20_20k_s1": 13,
    "adni_codebatch_predict1_c20_20k_s2": 10,
    "adni_codebatch_predict1_c32_20k_s1": 23,
    "adni_codebatch_predict1_c32_20k_s42": 20,
    "adni_codebatch_predict1_c32_20k_s2": 19,
}
RULED = (16, 20)  # H2's passes: parents inside the range stage 99's control validates, under its scaling assumption
UNTRAINED = "@untrained"

NAME = re.compile(r"^(?P<subject>\d{3}_S_\d+)_(?P<description>.+?)_(?:\d{14}_)?(?P<series>\d+a?)_RAS\.nii\.gz$")
IMAGE = re.compile(r"^I\d+$")
DERIVED = re.compile(r"MUSE|segmentation|mask|calibration|localizer", re.I)
KINDS = {"t1": re.compile(r"MPRAGE|MP-RAGE|SPGR|T1", re.I), "flair": re.compile("FLAIR", re.I)}
FOLDERS = {"t1": "t1", "flair": "t2"}
COLUMNS = (
    "subject",
    "t1_file",
    "t1_image_id",
    "t1_date",
    "t1_rule",
    "flair_file",
    "flair_image_id",
    "flair_date",
    "pair_gap_days",
    "fs_match",
    "fs_imageuid",
    "fs_examdate",
    "fs_gap_days",
    "fsver",
    "field_strength",
    "phase",
    "overallqc",
) + ANCHORS


# --- the anchor table (PC; no torch) -------------------------------------------------------------------------------


def normalized(description):
    return re.sub(r"_+", "_", description).strip("_").lower()


def days(a, b):
    return (date.fromisoformat(a[:10]) - date.fromisoformat(b[:10])).days


def raw_series(subject, raw_roots):
    """{image ID: (description, YYYY-MM-DD)} over every raw tree (one series may sit in several), with derived series
    (MUSE segmentations, masks, localizers) left out."""
    series = {}
    for root in raw_roots:
        folder = Path(root) / subject
        if not folder.is_dir():
            continue
        for description in sorted(p for p in folder.iterdir() if p.is_dir()):
            if DERIVED.search(description.name):
                continue
            for session in sorted(p for p in description.iterdir() if p.is_dir()):
                for image in sorted(p for p in session.iterdir() if p.is_dir() and IMAGE.match(p.name)):
                    series[image.name] = (description.name, session.name[:10])
    return series


def scan_identity(subject, registered, raw_roots):
    """Per view, the registered file and its raw series: the series of that kind whose description matches the file's,
    else the subject's only date for that kind. None where the date cannot be told; image_id is '' where one date holds
    several series of the kind."""
    series = raw_series(subject, raw_roots)
    out = {}
    for view, folder in FOLDERS.items():
        path = Path(registered) / subject / folder
        files = sorted(p.name for p in path.glob("*.nii.gz")) if path.is_dir() else []
        if len(files) != 1:
            out[view] = None
            continue
        m = NAME.match(files[0])
        kind = {
            i: s
            for i, s in series.items()
            if KINDS[view].search(s[0]) and not (view == "t1" and KINDS["flair"].search(s[0]))
        }
        same = {i: s for i, s in kind.items() if m and normalized(s[0]) == normalized(m["description"])}
        use = same or kind
        dates = {s[1] for s in use.values()}
        if len(dates) != 1:
            out[view] = None
            continue
        out[view] = {
            "file": files[0],
            "image_id": next(iter(use)) if len(use) == 1 else "",
            "date": dates.pop(),
            "rule": "description" if same else "only date",
        }
    return out


def freesurfer_rows(path):
    """UCSFFSX7 rows, FreeSurfer 7 only and one per image ID (the latest run): by image ID, by subject, and the columns."""
    by_image = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        for row in reader:
            if not str(row.get("FSVER", "")).startswith("7"):
                continue
            image = int(float(row["IMAGEUID"]))
            if image not in by_image or row["RUNDATE"] > by_image[image]["RUNDATE"]:
                by_image[image] = row
    by_subject = defaultdict(list)
    for row in by_image.values():
        by_subject[row["PTID"]].append(row)
    return by_image, by_subject, columns


def thickness_regions(columns):
    """The aparc regions FreeSurfer gives both a thickness (STxxTA) and an area (STxxSA) for."""
    return sorted(c[:-2] for c in columns if c.endswith("TA") and f"{c[:-2]}SA" in columns)


def match(subject, t1, by_image, by_subject, window=MATCH_DAYS):
    """(row, rule, days from the T1's date to the exam): the row with the T1's image ID, else the subject's exam nearest
    the T1's date within ``window`` days (ties: the later run)."""
    if t1 is None:
        return None, "no T1 series", None
    if t1["image_id"]:
        row = by_image.get(int(t1["image_id"][1:]))
        if row is not None and row["PTID"] == subject:
            return row, "image", days(row["EXAMDATE"], t1["date"])
    near = [r for r in by_subject.get(subject, ()) if abs(days(r["EXAMDATE"], t1["date"])) <= window]
    if not near:
        return None, "none", None
    row = min(near, key=lambda r: (abs(days(r["EXAMDATE"], t1["date"])), -date.fromisoformat(r["RUNDATE"]).toordinal()))
    return row, "date", days(row["EXAMDATE"], t1["date"])


def anchors_of(row, regions):
    """The seven anchors of one FreeSurfer row (nan where a field is missing or QC fails)."""

    def value(name, positive=True):
        try:
            x = float(row[name])
        except (KeyError, TypeError, ValueError):
            return math.nan
        return x if math.isfinite(x) and (x > 0 or (not positive and x >= 0)) else math.nan

    def total(*names, positive=True):
        xs = [value(n, positive) for n in names]
        return math.nan if any(math.isnan(x) for x in xs) else sum(xs)

    ta = [value(f"{r}TA") for r in regions]
    sa = [value(f"{r}SA") for r in regions]
    thick = math.nan
    if regions and not any(math.isnan(x) for x in ta + sa):
        thick = sum(t * s for t, s in zip(ta, sa)) / sum(sa)
    left, right = value("ST147SV"), value("ST148SV")
    out = {
        "icv": value("ST10CV"),
        "brain": total("ST154SV", "ST152SV"),
        "ventricle": math.log(total("ST37SV", "ST96SV", "ST30SV", "ST89SV")),
        "hippocampus": total("ST29SV", "ST88SV"),
        "thickness": thick,
        "wmh": math.log1p(total("ST128SV", positive=False)),
        "asymmetry": (left - right) / (left + right),
    }
    out = {k: (v if math.isfinite(v) else math.nan) for k, v in out.items()}
    failed = {k for k in row if k.endswith("QC") and str(row[k]).strip().lower() == "fail"}
    if "OVERALLQC" in failed:
        return dict.fromkeys(ANCHORS, math.nan)
    for qc in failed:
        for anchor in QC_BLANKS.get(qc, ()):
            out[anchor] = math.nan
    return out


def table(out, freesurfer, registered, raw_roots):
    by_image, by_subject, columns = freesurfer_rows(freesurfer)
    regions = thickness_regions(columns)
    if len(regions) != 68:
        print(f"warning: {len(regions)} thickness regions, not aparc's 68", flush=True)
    subjects = sorted(p.name for p in Path(registered).iterdir() if p.is_dir() and re.match(r"^\d{3}_S_\d+$", p.name))
    rows, counts = [], defaultdict(int)
    for subject in subjects:
        scans = scan_identity(subject, registered, raw_roots)
        t1, flair = scans["t1"], scans["flair"]
        fs, rule, gap = match(subject, t1, by_image, by_subject)
        anchors = anchors_of(fs, regions) if fs is not None else dict.fromkeys(ANCHORS, math.nan)
        pair_gap = abs(days(t1["date"], flair["date"])) if t1 and flair else ""
        row = {
            "subject": subject,
            "t1_file": t1["file"] if t1 else "",
            "t1_image_id": t1["image_id"] if t1 else "",
            "t1_date": t1["date"] if t1 else "",
            "t1_rule": t1["rule"] if t1 else "",
            "flair_file": flair["file"] if flair else "",
            "flair_image_id": flair["image_id"] if flair else "",
            "flair_date": flair["date"] if flair else "",
            "pair_gap_days": pair_gap,
            "fs_match": rule,
            "fs_imageuid": fs["IMAGEUID"] if fs else "",
            "fs_examdate": fs["EXAMDATE"] if fs else "",
            "fs_gap_days": gap if gap is not None else "",
            "fsver": fs["FSVER"] if fs else "",
            "field_strength": fs.get("FIELD_STRENGTH", "") if fs else "",
            "phase": fs.get("PHASE", "") if fs else "",
            "overallqc": fs.get("OVERALLQC", "") if fs else "",
            **{k: ("" if math.isnan(v) else repr(float(v))) for k, v in anchors.items()},
        }
        rows.append(row)
        counts[f"FreeSurfer match: {rule}"] += 1
        complete = all(row[a] != "" for a in ANCHORS)
        counts["every anchor present"] += complete
        if complete and pair_gap != "" and pair_gap <= SAME_VISIT:
            counts[f"every anchor present, views within {SAME_VISIT} days"] += 1
        if pair_gap != "" and pair_gap > 365:
            counts["views more than a year apart"] += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"TABLE {out}: {len(rows)} registered subjects", flush=True)
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}", flush=True)


# --- the untrained floor (GPU, beside the runs) --------------------------------------------------------------------


def calibration_batches(n, size=32):
    """Every row in order, in near-equal batches of at most ``size``. Never a batch of one, which a gauge in training
    mode cannot standardize: ADNI's 1,121 training subjects would leave one after 35 batches of 32."""
    return np.array_split(np.arange(n), max(1, -(-n // size)))


def calibrate(model, pool, train, device, size=32):
    """causal_bundle.calibrate for a bank with no latents, over every training subject: an untrained TailCode's
    per-cell statistics and gauges filled as cumulative averages, without touching a weight."""
    import torch

    with torch.no_grad():
        for gauge in pool.gauges:
            if isinstance(gauge, torch.nn.BatchNorm1d):
                gauge.reset_running_stats()
                gauge.momentum = None
        model.eval()
        pool.train()
        for i, rows in enumerate(calibration_batches(len(train), size)):
            pool.momentum = 1 / (i + 1)
            for gauge in pool.gauges:
                if not isinstance(gauge, torch.nn.BatchNorm1d):
                    gauge.momentum = 1 / (i + 1)
            x = train.images(rows, device)
            pool.pooled(model._encode(x, 2, None))
        pool.eval()


def floor(out_dir, runs):
    """Each --real run's untrained twin (its architecture at its own init), calibrated on the training subjects' clean
    images and then gauged as adni_width.export gauges a trained code; written in that export's layout."""
    import code_audit
    import torch
    import warm

    out_dir.mkdir(parents=True, exist_ok=True)
    device = warm.pick_device()
    for run in map(Path, runs):
        out = out_dir / f"{run.name}.npz"
        if out.exists():
            print("reuse", out.name, flush=True)
            continue
        report, model, pool, residual, step = code_audit.load_run(run, device, trained=False)
        if pool is None:
            raise SystemExit(f"{run.name}: the code must come from TailCode's head")
        a = report["args"]
        if str(a.get("real")) != "True":
            raise SystemExit(f"{run.name}: not a --real run")
        banks = {s: warm.Bank(a["bank"], s, a["t1key"], None, residual, real=True) for s in SPLITS}
        calibrate(model, pool, banks["train"], device)
        pool = warm.recalibrated_pool(model, pool, banks["train"], device)
        arrays = {}
        for split, bank in banks.items():
            arrays[f"code_{split}"] = np.stack(warm.features(model, bank, device, pool=pool)["code"]).astype(np.float32)
            arrays[f"ids_{split}"] = np.asarray(np.load(f"{a['bank']}/{split}_ids.npy", allow_pickle=True)).astype(str)
            if len(arrays[f"ids_{split}"]) != arrays[f"code_{split}"].shape[1]:
                raise SystemExit(f"{run.name}: {split} codes and IDs differ in number")
        meta = {
            "run": run.name,
            "step": 0,
            "untrained": True,
            "bank": a["bank"],
            "t1key": a["t1key"],
            "residual": residual,
            "units": int(a["content_units"]),
            "gauge": "calibrated, then recomputed",
        }
        np.savez_compressed(out, **arrays, meta=json.dumps(meta))
        print("FLOOR", out.name, {k: v.shape for k, v in arrays.items() if k.startswith("code")}, flush=True)
        del model, pool
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --- scoring (CPU; aggregates only) --------------------------------------------------------------------------------


def scan_name(file_name):
    """A registered scan's name with adni_bank's brain-stripped suffix removed, so the table's and the manifest's
    names compare."""
    return re.sub(r"(_brain_stripped|_brain)?\.nii\.gz$", ".nii.gz", file_name)


def load_anchors(path, same_visit=SAME_VISIT, manifest=None):
    """subject -> the seven anchors (nan where QC or FreeSurfer left one out), for every subject with icv; the
    subjects whose views are within ``same_visit`` days; and, with the bank's ``manifest``, the counts of its kept
    subjects whose table row names the same two scans (the rest are left out: their dates would be another scan's)."""
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows[row["subject"]] = row
    identity = None
    if manifest is not None:
        identity = {"same scans": 0, "other scans": 0, "not in the table": 0}
        with open(manifest, newline="") as f:
            for m in csv.DictReader(f):
                if str(m.get("excluded", "0")) not in ("0", ""):
                    continue
                row = rows.get(m["subject"])
                if row is None:
                    identity["not in the table"] += 1
                elif (scan_name(row["t1_file"]), scan_name(row["flair_file"])) == (
                    scan_name(m["t1_file"]),
                    scan_name(m["flair_file"]),
                ):
                    identity["same scans"] += 1
                else:
                    identity["other scans"] += 1
                    del rows[m["subject"]]
    values, near = {}, set()
    for subject, row in rows.items():
        if row["icv"] == "":
            continue
        values[subject] = np.array([float(row[a]) if row[a] != "" else np.nan for a in ANCHORS])
        if row["pair_gap_days"] != "" and int(float(row["pair_gap_days"])) <= same_visit:
            near.add(subject)
    return values, near, identity


def groups_of(values, ids_train, ids_held, keep):
    """The target columns, grouped by the subjects they are scored on: [(names, rows_train, rows_held, y_train,
    y_held)]. icv on every kept subject; each other anchor on the kept subjects that have it, adjusted (residualized on
    icv by a line fitted on its own training subjects) and as measured. Columns on the same subjects share a group, and
    so share each readout's fit."""
    base_train = [i for i, s in enumerate(ids_train) if keep(s)]
    base_held = [i for i, s in enumerate(ids_held) if keep(s)]
    merged = {}
    for j, anchor in enumerate(ANCHORS):
        tr = np.array([i for i in base_train if np.isfinite(values[ids_train[i]][j])], dtype=int)
        he = np.array([i for i in base_held if np.isfinite(values[ids_held[i]][j])], dtype=int)
        y_tr = np.stack([values[ids_train[i]] for i in tr])
        y_he = np.stack([values[ids_held[i]] for i in he])
        if j == 0:
            columns = {anchor: (y_tr[:, 0], y_he[:, 0])}
        else:
            coef = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), y_tr[:, 0]]), y_tr[:, j], rcond=None)[0]

            def adjusted(y):
                return y[:, j] - np.column_stack([np.ones(len(y)), y[:, 0]]) @ coef

            columns = {anchor: (adjusted(y_tr), adjusted(y_he)), f"raw:{anchor}": (y_tr[:, j], y_he[:, j])}
        group = merged.setdefault((tuple(tr), tuple(he)), {"train": tr, "held": he, "columns": {}})
        group["columns"].update(columns)
    out = []
    for g in merged.values():
        names = list(g["columns"])
        y_tr = np.column_stack([g["columns"][n][0] for n in names])
        y_he = np.column_stack([g["columns"][n][1] for n in names])
        out.append((names, g["train"], g["held"], y_tr, y_he))
    return out


def r2(y, p):
    if y.shape != p.shape:
        raise ValueError(f"targets {y.shape} and predictions {p.shape} differ in shape")
    return 1.0 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def predict(x_train, x_held, y_train):
    """Held-out predictions of every target column: ridge on the standardized code (penalty per target by
    leave-one-out) and panel_check.LooKernel (setting per target by leave-one-out)."""
    import panel_check
    from sklearn.linear_model import RidgeCV

    mean, sd = x_train.mean(0), x_train.std(0) + 1e-12
    ridge = RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True).fit((x_train - mean) / sd, y_train)
    kernel = panel_check.LooKernel(x_train, x_held)
    columns = [kernel.predict(y_train[:, [j]])[0][:, 0] for j in range(y_train.shape[1])]
    # RidgeCV returns one column flat; keep (subjects, targets) so a one-target group (icv alone) cannot broadcast
    linear = np.asarray(ridge.predict((x_held - mean) / sd)).reshape(len(x_held), y_train.shape[1])
    return {"linear": linear, "kernel": np.column_stack(columns)}


def boot_indices(n, seed=0):
    return np.random.default_rng(seed).integers(0, n, (BOOT, n))


def boot_r2(y, p, idx, chunk=100):
    """(BOOT, targets) R2 over resampled held-out subjects."""
    if y.shape != p.shape:
        raise ValueError(f"targets {y.shape} and predictions {p.shape} differ in shape")
    out = []
    for s in range(0, len(idx), chunk):
        i = idx[s : s + chunk]
        yy, pp = y[i], p[i]
        out.append(1.0 - ((yy - pp) ** 2).sum(1) / ((yy - yy.mean(1, keepdims=True)) ** 2).sum(1))
    return np.concatenate(out)


def interval(samples):
    return np.percentile(samples, 2.5, axis=0), np.percentile(samples, 97.5, axis=0)


def site_accuracy(x_train, x_held, sites_train, sites_held):
    """Balanced accuracy of the site (PTID's first three digits) by logistic regression on the standardized code, over
    sites with at least SITE_MIN training subjects; chance is one over their number."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    counts = defaultdict(int)
    for s in sites_train:
        counts[s] += 1
    kept = {s for s, n in counts.items() if n >= SITE_MIN}
    tr = np.array([s in kept for s in sites_train])
    te = np.array([s in kept for s in sites_held])
    if len(kept) < 2 or not te.any():
        return {"balanced_accuracy": None, "chance": None, "sites": len(kept), "heldout": int(te.sum())}
    mean, sd = x_train[tr].mean(0), x_train[tr].std(0) + 1e-12
    model = LogisticRegression(max_iter=5000).fit((x_train[tr] - mean) / sd, np.asarray(sites_train)[tr])
    guess = model.predict((x_held[te] - mean) / sd)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(np.asarray(sites_held)[te], guess)),
        "chance": 1.0 / len(kept),
        "sites": len(kept),
        "heldout": int(te.sum()),
    }


def heldout_ids(d):
    return np.concatenate([d["ids_val"], d["ids_test"]]).astype(str)


def heldout_codes(d):
    return np.concatenate([d["code_val"], d["code_test"]], axis=1)


def image_scores(bank):
    """Each view's 64 PCA scores on the bank's stored basis (residual_bank's: fitted on training subjects, over the
    population mask it computes), per split: the image summary, a reference no network has touched."""
    import residual

    sample = np.asarray(np.load(f"{bank}/train_flair.npy", mmap_mode="r")[:200], dtype=np.float32)
    mask = (sample != 0).mean(0) >= 0.5
    scores = {}
    for split in SPLITS:
        views = []
        for key in ("t1", "flair"):
            basis = np.load(f"{bank}/basis_{key}.npz")
            mean, vectors = basis["mean"], basis["basis"]
            images = np.load(f"{bank}/{split}_{key}.npy", mmap_mode="r")
            views.append(
                np.stack(
                    [
                        vectors.T @ (residual.standard(np.asarray(images[i], dtype=np.float32), mask) - mean)
                        for i in range(len(images))
                    ]
                )
            )
        scores[split] = np.stack(views).astype(np.float32)
        scores[f"ids_{split}"] = np.asarray(np.load(f"{bank}/{split}_ids.npy", allow_pickle=True)).astype(str)
    return scores


def chart_matches_parent(path, chart, meta, ids, parent_export):
    """A chart's rows must be its parent's subjects in its parent's order (code audit, 3 Dec). Charts adni_width.chart
    writes since then carry the subject IDs and the parent's training step, and both are checked here; older charts
    carry neither (False: only their row counts can be checked)."""
    if "ids_train" not in chart.files:
        return False
    same = np.array_equal(chart["ids_train"].astype(str), ids[0]) and np.array_equal(
        chart["ids_heldout"].astype(str), ids[1]
    )
    if not same:
        raise SystemExit(f"{Path(path).name}: its rows are not its parent's subjects in its parent's order")
    step = meta.get("parent_step")
    if step is not None:
        with np.load(parent_export) as d:
            have = json.loads(str(d["meta"])).get("step") if "meta" in d.files else None
        if have is not None and have != step:
            raise SystemExit(f"{Path(path).name}: charted from its parent at step {step}; the export is at step {have}")
    return True


def representations(codes, floors, chart_dirs, bank):
    """label -> (kind, units, parent or None, code_train (2, n, d), code_heldout (2, m, d)), with the training and
    held-out IDs every representation shares."""
    reps, ids = {}, None

    def same_ids(train, held, label):
        nonlocal ids
        if ids is None:
            ids = (train, held)
        elif not (np.array_equal(ids[0], train) and np.array_equal(ids[1], held)):
            raise SystemExit(f"{label}: its subjects differ from the first code's")

    exports = {}
    for label, path in codes.items():
        d = np.load(path)
        same_ids(d["ids_train"].astype(str), heldout_ids(d), label)
        exports[label] = path
        reps[label] = ("code", d["code_train"].shape[2], None, d["code_train"], heldout_codes(d))
    for label, path in floors.items():
        d = np.load(path)
        if label not in codes:
            raise SystemExit(f"floor {label} has no trained code")
        same_ids(d["ids_train"].astype(str), heldout_ids(d), label + UNTRAINED)
        reps[label + UNTRAINED] = ("floor", d["code_train"].shape[2], label, d["code_train"], heldout_codes(d))
    legacy = []
    for folder in chart_dirs:
        for path in sorted(Path(folder).glob("*_u*.npz")):
            c = np.load(path)
            meta = json.loads(str(c["meta"]))
            parent = meta["parent"]
            if parent not in codes:
                continue
            train, held = c["code_train"], c["code_heldout"]
            if train.shape[1] != len(ids[0]) or held.shape[1] != len(ids[1]):
                raise SystemExit(f"{path.name}: its rows differ from its parent's subjects")
            if not chart_matches_parent(path, c, meta, ids, codes[parent]):
                legacy.append(path.name)
            reps[path.stem] = ("chart", int(meta["units"]), parent, train, held)
    if legacy:
        print(f"{len(legacy)} chart(s) carry no subject IDs (written before 3 Dec); their rows are taken in their "
              f"parents' order: {', '.join(legacy)}", flush=True)
    if bank is not None:
        s = image_scores(bank)
        same_ids(s["ids_train"], np.concatenate([s["ids_val"], s["ids_test"]]), "image")
        reps["image"] = ("image", s["train"].shape[2], None, s["train"], np.concatenate([s["val"], s["test"]], axis=1))
    return reps, ids


def score(out, anchor_csv, codes, floors, chart_dirs, bank, manifest=None):
    values, near, identity = load_anchors(anchor_csv, manifest=manifest)
    if identity is not None:
        print("the bank's kept subjects against the table: " + ", ".join(f"{k} {v}" for k, v in identity.items()))
    reps, (ids_train, ids_held) = representations(codes, floors, chart_dirs, bank)
    report = {
        "settings": {
            "same_visit_days": SAME_VISIT,
            "match_days": MATCH_DAYS,
            "targets": list(TARGETS),
            "ridge_alphas": RIDGE_ALPHAS.tolist(),
            "boot": BOOT,
            "site_min": SITE_MIN,
        },
        "identity": identity,
        "representations": {k: {"kind": v[0], "units": int(v[1]), "parent": v[2]} for k, v in reps.items()},
        "subjects": {},
        "r2": {},
        "versus": {},
        "site": {},
    }
    for subset in SUBSETS:
        keep = (lambda s: s in values and s in near) if subset == "same_visit" else (lambda s: s in values)
        # every chart on the main subjects; on every subject, only what the rules and tables name
        scored = {
            k: v for k, v in reps.items() if subset == "same_visit" or v[0] != "chart" or is_method_chart(v[2], v[1])
        }
        groups = groups_of(values, ids_train, ids_held, keep)
        report["subjects"][subset] = {
            name: {"train": len(tr), "heldout": len(he)} for names, tr, he, _, _ in groups for name in names
        }
        print(
            f"{subset}: {len(scored)} representations, {len(groups)} subject groups: "
            + "; ".join(f"{'/'.join(n)} {len(tr)}+{len(he)}" for n, tr, he, _, _ in groups),
            flush=True,
        )
        r2s, versus, sites = {}, {}, {}
        for g, (names, tr, he, y_tr, y_he) in enumerate(groups):
            idx = boot_indices(len(he), seed=g)
            predictions = {}
            for label, (kind, units, parent, train, held) in scored.items():
                for v, view in enumerate(VIEWS):
                    pred = predict(train[v][tr].astype(np.float64), held[v][he].astype(np.float64), y_tr)
                    for readout in READOUTS:
                        predictions[(label, view, readout)] = pred[readout]
                        point = r2(y_he, pred[readout])
                        lo, hi = interval(boot_r2(y_he, pred[readout], idx))
                        cell = r2s.setdefault(label, {}).setdefault(view, {}).setdefault(readout, {})
                        for j, name in enumerate(names):
                            cell[name] = {"r2": float(point[j]), "lo": float(lo[j]), "hi": float(hi[j])}
            for label, (kind, units, parent, _, _) in scored.items():
                if parent is None or parent not in scored:
                    continue
                versus.setdefault(label, {"against": parent})
                for view in VIEWS:
                    for readout in READOUTS:
                        a, b = predictions[(label, view, readout)], predictions[(parent, view, readout)]
                        diff = r2(y_he, a) - r2(y_he, b)
                        lo, hi = interval(boot_r2(y_he, a, idx) - boot_r2(y_he, b, idx))
                        cell = versus[label].setdefault(view, {}).setdefault(readout, {})
                        for j, name in enumerate(names):
                            cell[name] = {"diff": float(diff[j]), "lo": float(lo[j]), "hi": float(hi[j])}
            print(f"  group {'/'.join(names)} scored", flush=True)
        rows_train = np.array([i for i, s in enumerate(ids_train) if keep(s)], dtype=int)
        rows_held = np.array([i for i, s in enumerate(ids_held) if keep(s)], dtype=int)
        site_of = [s[:3] for s in ids_train[rows_train]], [s[:3] for s in ids_held[rows_held]]
        for label, (kind, units, parent, train, held) in scored.items():
            if kind == "chart" and not is_method_chart(parent, units):
                continue
            for v, view in enumerate(VIEWS):
                x_train, x_held = train[v][rows_train].astype(np.float64), held[v][rows_held].astype(np.float64)
                sites.setdefault(label, {})[view] = site_accuracy(x_train, x_held, *site_of)
        for label in scored:
            if label in r2s and (subset == "same_visit") and reps[label][0] != "chart":
                shown = " ".join(f"{t} {r2s[label]['T1']['kernel'][t]['r2']:+.2f}" for t in MAIN)
                print(f"  {label}: kernel R2 (T1) {shown}", flush=True)
        report["r2"][subset], report["versus"][subset], report["site"][subset] = r2s, versus, sites
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


def is_method_chart(parent, units):
    """The pick's chart at its reading + 1: what the method returns."""
    for pick, k in PICKS.values():
        if parent == pick and units == k + 1:
            return True
    return False


# --- the rules (from the aggregates) -------------------------------------------------------------------------------


def chart_label(parent, units):
    return f"{parent}_u{units}"


def h1(report, subset="same_visit", readout="kernel"):
    """Per pick and view, the adjusted anchors the code reads at least GAIN above its untrained twin."""
    counts = {}
    for units, (pick, _) in PICKS.items():
        row = report["versus"][subset][pick + UNTRAINED]
        # versus of the floor is floor minus code; the gain is its negative
        counts[units] = {view: sum(-row[view][readout][t]["diff"] >= GAIN for t in ADJUSTED) for view in VIEWS}
    every = [n for c in counts.values() for n in c.values()]
    verdict = "works" if min(every) >= H1[0] else "fails" if min(every) <= H1[1] else "unresolved"
    return verdict, counts


def h2(report, subset="same_visit", readout="kernel", passes=None):
    """Per pass, the largest drop (parent minus chart) over icv and the six adjusted anchors in both views, for the
    pick's chart at k + 1 (passes: RULED by default)."""
    passes = RULED if passes is None else passes
    drops = {}
    for units in passes:
        pick, k = PICKS[units]
        row = report["versus"][subset][chart_label(pick, k + 1)]
        drops[units] = {view: {t: -row[view][readout][t]["diff"] for t in MAIN} for view in VIEWS}
    worst = max(d for p in drops.values() for v in p.values() for d in v.values())
    verdict = "works" if worst <= DROP[0] else "fails" if worst > DROP[1] else "unresolved"
    return verdict, worst, drops


def anchor_width(report, parent, subset="same_visit", readout="kernel", within=WITHIN):
    """The narrowest charted width whose R2 is within ``within`` of the parent's on icv and the six adjusted anchors in
    both views (None when no chart is)."""
    widths = sorted(
        r["units"]
        for label, r in report["representations"].items()
        if r["kind"] == "chart" and r["parent"] == parent and label in report["versus"][subset]
    )
    for u in widths:
        row = report["versus"][subset][chart_label(parent, u)]
        if all(-row[view][readout][t]["diff"] <= within for view in VIEWS for t in MAIN):
            return u
    return None


def read(paths):
    for path in paths:
        report = json.loads(Path(path).read_text())
        n = report["subjects"]
        print(
            f"Stage 105 ({path}). Subjects per anchor, training + held-out: views within {SAME_VISIT} days "
            "(the rules' subjects); every subject with the anchor (described)"
        )
        for t in ANCHORS:
            print(
                f"  {t:12s} {n['same_visit'][t]['train']} + {n['same_visit'][t]['heldout']}; "
                f"{n['all'][t]['train']} + {n['all'][t]['heldout']}"
            )
        verdict, counts = h1(report)
        print(f"\nH1, training put anatomy in the code: {verdict.upper()}")
        for units, c in counts.items():
            print(
                f"  {units}-unit pick: adjusted anchors read >= {GAIN:.2f} above the untrained twin: "
                + ", ".join(f"{v} {c[v]} of {len(ADJUSTED)}" for v in VIEWS)
            )
        verdict, worst, drops = h2(report)
        print(f"\nH2, the method's chart keeps its parent's anatomy: {verdict.upper()} (largest drop {worst:+.3f})")
        for units in list(RULED) + [u for u in PICKS if u not in RULED]:
            pick, k = PICKS[units]
            _, _, d = h2(report, passes=(units,))
            tag = "" if units in RULED else " (described)"
            print(
                f"  {units} units, chart at {k + 1}{tag}: "
                + "; ".join(f"{v} " + " ".join(f"{t} {d[units][v][t]:+.3f}" for t in MAIN) for v in VIEWS)
            )
        print("\nH3 (described): the anchor width beside the label-free reading")
        for parent, k in READINGS.items():
            if parent in report["representations"]:
                print(f"  {parent}: anchors need {anchor_width(report, parent)} units; the label-free reading is {k}")
        print("\nDescribed: held-out R2 by representation (kernel; T1 / FLAIR)")
        r2s = report["r2"]["same_visit"]
        show = [p for p, _ in PICKS.values()] + [p + UNTRAINED for p, _ in PICKS.values()]
        show += [chart_label(p, k + 1) for p, k in PICKS.values()] + ["image"]
        print("  " + " " * 44 + " ".join(f"{t:>13s}" for t in MAIN))
        for label in show:
            if label in r2s:
                print(
                    f"  {label:44s}"
                    + " ".join(
                        f"{r2s[label]['T1']['kernel'][t]['r2']:+.2f} / {r2s[label]['FLAIR']['kernel'][t]['r2']:+.2f}"
                        for t in MAIN
                    )
                )
        print("\nDescribed: site (PTID prefix) read from the code, balanced accuracy T1 / FLAIR (chance)")
        for label, row in report["site"]["same_visit"].items():
            if row["T1"]["balanced_accuracy"] is None:
                print(f"  {label:44s} not read: {row['T1']['sites']} sites with {SITE_MIN} training subjects")
                continue
            print(
                f"  {label:44s} {row['T1']['balanced_accuracy']:.2f} / {row['FLAIR']['balanced_accuracy']:.2f} "
                f"({row['T1']['chance']:.3f}, {row['T1']['sites']} sites)"
            )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("out", type=Path)
    t.add_argument("--freesurfer", required=True)
    t.add_argument("--registered", required=True)
    t.add_argument("--raw", nargs="+", required=True)
    f = sub.add_parser("floor")
    f.add_argument("out_dir", type=Path)
    f.add_argument("runs", nargs="+")
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--anchors", required=True)
    s.add_argument("--codes", nargs="+", required=True, metavar="LABEL=EXPORT")
    s.add_argument("--floors", nargs="*", default=[], metavar="LABEL=EXPORT")
    s.add_argument("--charts", nargs="*", default=[])
    s.add_argument("--bank", default=None)
    s.add_argument(
        "--manifest", default=None, help="the bank's manifest.csv: keep subjects whose scans the table names"
    )
    r = sub.add_parser("read")
    r.add_argument("paths", nargs="+")
    a = p.parse_args()
    if a.cmd == "table":
        table(a.out, a.freesurfer, a.registered, a.raw)
    elif a.cmd == "floor":
        floor(a.out_dir, a.runs)
    elif a.cmd == "score":
        pairs = lambda args: dict(x.split("=", 1) for x in args)  # noqa: E731
        score(a.out, a.anchors, pairs(a.codes), pairs(a.floors), a.charts, a.bank, a.manifest)
    else:
        read(a.paths)


if __name__ == "__main__":
    sys.exit(main())
