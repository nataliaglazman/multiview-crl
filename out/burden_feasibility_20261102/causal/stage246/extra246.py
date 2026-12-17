"""Stage 246's extra rows (rules in causal/stage246/NOTES.md, written before this code): AMIGO people with a T1 and a
3D FLAIR in one session, through the bank's chain on the cluster, into an extra bank of training rows; gates P and E.
Runs inside Run:ai jobs (job_pre246.sh). Prints counts only; every per-person file stays under OUT on the cluster.

    select OUT [--amigo DIR] [--manifest CSV] [--visit1 CSV]   the people and files -> OUT/selection.csv, counts
    chain  OUT --shard I --of N [--workers W] [--template NII] the chain for persons I, I + N, ... (preproc246 image)
    bank   OUT --reference BANK [--workers W]                  QC and the bank's steps -> OUT/bank, OUT/gate_p
    gates  OUT --reference BANK [--manifest CSV]               gate P (the route) and gate E (the rows) -> gates.json

The selection (NOTES, "The people added"): each person's earliest session holding a T1 (a file ending _T1w, _T1 or
_MPRAGE) and a FLAIR (_FLAIR), both 3D with their largest voxel side at most 1.6 mm in the header; the first of each
kind by file name. "Earliest" by each folder's session labels (SESSION_ORDER). ADNI people (ADNI3, ADNI_MRI,
ADNI2_Baseline, in that priority) only when their roster number is not in the bank's manifest. Gate P's people are bank
training people whose own scans (the image IDs of the bank's visit 1, from the PC's longitudinal manifest) are in
AMIGO's ADNI3 folder; 20 drawn with seed 246.

The chain is longitudinal_preproc.py's: RAS (nibabel), reg_aladin -rigOnly on the CPU and reg_resample to the bank's
template, BET -f 0.5 -g 0, SynthStrip 1.6 on BET's output. Only SynthStrip's stripped image and mask are kept, the
two files adni_bank.py reads. The bank step is adni_bank.py's QC rule and steps 1-4 (its own functions), on the
reference bank's settings and grid.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

AMIGO = "/nfs/project/AMIGO"
ADNI_FOLDERS = ("ADNI_MRI", "ADNI2_Baseline")  # a person in both: the first folder with a session
# Correction 2 (17 Dec): AMIGO's ADNI3 copies (rawdata and sourcedata) carry no usable orientation, so they are not used
UNUSABLE = {"ADNI3": "no usable orientation (qform quaternion 0, 0, 0 with offsets about 400 mm from the template, "
                     "no sform)"}
COHORTS = ("SABRE", "EPAD", "PREVENTAD", "POPPY")
FOLDERS = ADNI_FOLDERS + COHORTS
MAX_SIDE = 1.6
KINDS = {"t1": re.compile(r"_(T1w|T1|MPRAGE)\.nii(\.gz)?$"), "flair": re.compile(r"_FLAIR\.nii(\.gz)?$")}
VIEW_DIR = {"t1": "t1", "flair": "t2"}
GATE_P_N = 20
GATE_P_SEED = 246
GATE_P_MEDIAN = 0.90
COLUMNS = ("purpose", "folder", "sub", "ses", "rid", "t1", "flair", "t1_side", "flair_side", "bank_row")
REG_ALADIN = "reg_aladin"
REG_RESAMPLE = "reg_resample"
SYNTHSTRIP = ("/usr/bin/python3", "/freesurfer/mri_synthstrip")
PHASES = ("EN", "BL", "FU")  # PREVENT-AD: enrolment, baseline, follow-up
RELAXED_QUATERNION = 1e-6  # a qform quaternion whose w^2 lies within this of 0 reads as w = 0 (nibabel 5.2: 3.6e-7)
MAX_FAILED_SHARE = 0.05  # a shard with more failed scans than this is FAILED: a fault to look at, not a person
EARLY_SCANS = 64  # a shard stops when more than half of its first EARLY_SCANS scans fail


def session_order(folder, ses):
    """The sort key of a session label within its folder (earliest first), or None for a label of another form:
    ADNI_MRI ses-M<months>; ADNI3 and ADNI2_Baseline a date (YYYYMMDD or YYYY-MM-DD); SABRE ses-v<visit>; EPAD and
    POPPY ses-<number>; PREVENT-AD ses-<PRE|NAP><EN|BL|FU><months> (months, then EN < BL < FU)."""
    label = ses[4:] if ses.startswith("ses-") else None
    if label is None:
        return None
    if folder == "ADNI_MRI":
        m = re.fullmatch(r"M(\d+)", label)
        return (int(m.group(1)), label) if m else None
    if folder in ("ADNI3", "ADNI2_Baseline"):
        digits = label.replace("-", "")
        ok = re.fullmatch(r"\d{8}", digits) and re.fullmatch(r"\d{8}|\d{4}-\d{2}-\d{2}", label)
        return (int(digits), label) if ok else None
    if folder == "SABRE":
        m = re.fullmatch(r"v(\d+)", label)
        return (int(m.group(1)), label) if m else None
    if folder in ("EPAD", "POPPY"):
        return (int(label), label) if label.isdigit() else None
    if folder == "PREVENTAD":
        m = re.fullmatch(r"(PRE|NAP)(EN|BL|FU)(\d+)", label)
        return (int(m.group(3)), PHASES.index(m.group(2)), label) if m else None
    raise ValueError(f"unknown folder {folder}")


def roster_number(folder, sub):
    """An ADNI person's roster number from AMIGO's subject label (ADNI_MRI sub-ADNI<site>S<rid>, ADNI3 and
    ADNI2_Baseline sub-<rid>), or None."""
    label = sub[4:] if sub.startswith("sub-") else ""
    if folder == "ADNI_MRI":
        m = re.fullmatch(r"ADNI\d{3}S(\d{4,5})", label)
        return int(m.group(1)) if m else None
    return int(label) if label.isdigit() else None


def header(path):
    """(largest voxel side, whether the image is 3D, whether its qform quaternion needs RELAXED_QUATERNION) from the
    NIfTI header alone: no affine is built, so a header with an imprecise quaternion still reads."""
    import gzip
    import struct

    import nibabel as nib

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(str(path), "rb") as stream:
        first = stream.read(4)
        klass = nib.Nifti2Header if 540 in struct.unpack("<i", first) + struct.unpack(">i", first) else nib.Nifti1Header
    with opener(str(path), "rb") as stream:
        hdr = klass.from_fileobj(stream, check=False)
    shape = hdr.get_data_shape()
    three = len(shape) == 3 or (len(shape) == 4 and shape[3] == 1)
    try:
        hdr.get_qform_quaternion()
        imprecise = False
    except ValueError:
        imprecise = True
    return float(max(hdr.get_zooms()[:3])), three, imprecise


def candidates(session, counts):
    """{kind: (path, side)} of a session's first qualifying T1 and FLAIR by file name; {} when either is missing."""
    found = {}
    anat = session / "anat"
    if not anat.is_dir():
        return {}
    names = sorted(p.name for p in anat.iterdir())
    for kind, pattern in KINDS.items():
        for name in names:
            if not pattern.search(name):
                continue
            side, three, imprecise = header(anat / name)
            if not three:
                counts["candidate not 3D"] += 1
                continue
            if side <= MAX_SIDE:
                found[kind] = (str(anat / name), side)
                counts["chosen file with an imprecise qform quaternion"] += int(imprecise)
                break
        if kind not in found:
            return {}
    return found


def earliest(folder, subject_dir, counts):
    """(session label, {kind: (path, side)}) of a person's earliest qualifying session, or None."""
    sessions = []
    for ses in subject_dir.iterdir():
        if not ses.is_dir() or not ses.name.startswith("ses-"):
            continue
        key = session_order(folder, ses.name)
        if key is None:
            counts[f"{folder}: session label of another form"] += 1
            continue
        sessions.append((key, ses))
    for _, ses in sorted(sessions):
        found = candidates(ses, counts)
        if found:
            return ses.name, found
    return None


def manifest_rids(path):
    """The roster numbers of every person in the bank's manifest (excluded ones included), and the manifest rows."""
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {int(r["subject"].split("_")[-1]) for r in rows}, rows


def subject_dirs(root, folder):
    raw = Path(root) / folder / "rawdata"
    return sorted((p for p in raw.iterdir() if p.is_dir() and p.name.startswith("sub-")), key=lambda p: p.name)


GATE_P_SELECTION = "selection_gate_p.csv"
GATE_P_FOLDER = "visit1"  # correction 3: the bank's own visit-1 scans, stored on the PC, copied to gate_p_raw/


def gate_p_draw(out, manifest_path, visit1, raw):
    """Correction 3: gate P's 20 people, drawn among the bank's training people (kept rows) whose two visit-1 scans
    (the bank's own, by image ID) are listed in ``visit1`` and stored on the PC, which copies each person's T1 and
    FLAIR to ``raw``/<subject>/{t1,flair}.nii after this draw. Writes OUT/selection_gate_p.csv (subject IDs: it
    stays on the cluster) and prints counts only."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids = {}
    with open(visit1, newline="") as stream:
        for r in csv.DictReader(stream):
            ids.setdefault(r["subject"], {})[r["view"]] = r["image"]
    _, manifest = manifest_rids(manifest_path)
    train = {r["subject"]: int(r["row"]) for r in manifest if r["split"] == "train" and int(r["row"]) >= 0}
    eligible = [s for s in sorted(train, key=lambda s: int(s.split("_")[-1])) if set(ids.get(s, {})) == {"t1", "flair"}]
    print(f"gate P: {len(ids)} people listed with visit-1 scans; {len(eligible)} of them bank training people (kept "
          f"rows) with both views", flush=True)
    if len(eligible) < GATE_P_N:
        raise SystemExit(f"gate P needs {GATE_P_N} people, found {len(eligible)}")
    picked = sorted(np.random.default_rng(GATE_P_SEED).choice(len(eligible), GATE_P_N, replace=False))
    rows = [{"purpose": "gate_p", "folder": GATE_P_FOLDER, "sub": eligible[i], "ses": "visit1",
             "rid": int(eligible[i].split("_")[-1]), "t1": str(Path(raw) / eligible[i] / "t1.nii"),
             "flair": str(Path(raw) / eligible[i] / "flair.nii"), "t1_side": "", "flair_side": "",
             "bank_row": train[eligible[i]]} for i in picked]
    with open(out / GATE_P_SELECTION, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"gate P: {len(rows)} drawn with default_rng({GATE_P_SEED}); their files go to {raw}", flush=True)
    print("DRAW DONE", flush=True)


def select(out, root, manifest_path, visit1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    rids, manifest = manifest_rids(manifest_path)
    counts["bank manifest people"] = len(rids)
    rows, taken = [], set()
    for folder, reason in UNUSABLE.items():
        counts[f"{folder}: people not used, {reason}"] = len(subject_dirs(root, folder))
    for folder in FOLDERS:
        chosen = 0
        for sub in subject_dirs(root, folder):
            counts[f"{folder}: people"] += 1
            rid = None
            if folder in ADNI_FOLDERS:
                rid = roster_number(folder, sub.name)
                if rid is None:
                    counts[f"{folder}: subject label of another form"] += 1
                    continue
                if rid in rids:
                    counts[f"{folder}: in the bank's manifest"] += 1
                    continue
                if rid in taken:
                    counts[f"{folder}: taken from an earlier folder"] += 1
                    continue
            hit = earliest(folder, sub, counts)
            if hit is None:
                counts[f"{folder}: no qualifying session"] += 1
                continue
            ses, found = hit
            if rid is not None:
                taken.add(rid)
            rows.append({"purpose": "extra", "folder": folder, "sub": sub.name, "ses": ses,
                         "rid": "" if rid is None else rid, "t1": found["t1"][0], "flair": found["flair"][0],
                         "t1_side": round(found["t1"][1], 3), "flair_side": round(found["flair"][1], 3),
                         "bank_row": ""})
            chosen += 1
        counts[f"{folder}: chosen"] = chosen
    counts["extra people chosen"] = len(rows)
    counts["gate P people (deferred by correction 2: its ADNI3 files are unusable)"] = 0
    with open(out / "selection.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(sorted(counts.items()))
    (out / "selection_counts.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(f"{k}: {v}", flush=True)
    print("SELECT DONE", flush=True)


def read_selection(out, selection="selection.csv"):
    with open(Path(out) / selection, newline="") as stream:
        return list(csv.DictReader(stream))


def tag_of(selection):
    """"" for the main selection, "_gate_p" for selection_gate_p.csv: names its logs apart."""
    return "" if selection == "selection.csv" else "_" + Path(selection).stem.removeprefix("selection_")


def person_dir(out, row):
    return Path(out) / "chain" / row["folder"] / row["sub"] / row["ses"]


def stem_of(path):
    name = Path(path).name
    return name[: -len(".nii.gz")] if name.endswith(".nii.gz") else name[: -len(".nii")]


def finals(stem):
    return (f"{stem}_RAS_brain_stripped.nii.gz", f"{stem}_RAS_brain_mask.nii.gz")


def view_done(folder, stem):
    return folder.is_dir() and all((folder / f).is_file() for f in finals(stem))


def save_canonical(src, out):
    """nibabel's RAS copy of ``src`` written to ``out``; True when its qform quaternion needed RELAXED_QUATERNION
    (nibabel refuses it at its own threshold), False otherwise."""
    import nibabel as nib

    try:
        nib.save(nib.as_closest_canonical(nib.load(str(src))), str(out))
        return False
    except ValueError as error:
        if "w2 should be positive" not in str(error):
            raise
    old = nib.Nifti1Header.quaternion_threshold
    nib.Nifti1Header.quaternion_threshold = RELAXED_QUATERNION
    try:
        nib.save(nib.as_closest_canonical(nib.load(str(src))), str(out))
    finally:
        nib.Nifti1Header.quaternion_threshold = old
    return True


def run_chain(src, target, template):
    """One scan through the chain into ``target`` (a view folder); only the two final files are kept. The tools run
    inside the scan's temporary folder, so every path is made absolute first (os.path.abspath, which keeps a symlink's
    own name). Returns the status and, for a failed tool, the last lines it printed."""
    src, target, template = (Path(os.path.abspath(p)) for p in (src, target, template))
    stem = stem_of(src)
    if view_done(target, stem):
        return "skipped", ""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=target.parent, prefix=".tmp_"))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", FSLOUTPUTTYPE="NIFTI_GZ")
    ras = tmp / f"{stem}_RAS.nii.gz"
    try:
        relaxed = save_canonical(src, ras)
    except Exception as error:  # noqa: BLE001 - an unreadable file fails this person, not the job
        shutil.rmtree(tmp)
        return f"failed: reorient {type(error).__name__}", str(error)[:300]
    (tmp / "registered").mkdir()
    res, aff = tmp / "registered" / ras.name, tmp / f"{stem}_RAS_aff.txt"
    brain = tmp / f"{stem}_RAS_brain"
    stripped, mask = (tmp / f for f in finals(stem))
    steps = (
        ("reg_aladin", [REG_ALADIN, "-aff", aff, "-flo", ras, "-nac", "-omp", "1", "-platf", "0", "-ref", template,
                        "-res", res, "-rigOnly"]),
        ("reg_resample", [REG_RESAMPLE, "-flo", ras, "-inter", "1", "-omp", "1", "-ref", template, "-trans", aff,
                          "-res", res]),
        ("bet", [f"{env.get('FSLDIR', '/opt/fsl')}/bin/bet", res, brain, "-f", "0.5", "-g", "0"]),
        ("synthstrip", [*SYNTHSTRIP, "-i", f"{brain}.nii.gz", "-o", stripped, "-m", mask]),
    )
    for name, cmd in steps:
        r = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, env=env, cwd=tmp)
        if r.returncode != 0:
            shutil.rmtree(tmp)
            return f"failed: {name} exit {r.returncode}", "\n".join((r.stdout + r.stderr).strip().splitlines()[-5:])
    keep = tmp / "keep"
    keep.mkdir()
    for f in (stripped, mask):
        f.rename(keep / f.name)
    if target.exists():
        shutil.rmtree(target)
    keep.rename(target)
    shutil.rmtree(tmp)
    return ("done (relaxed quaternion)" if relaxed else "done"), ""


def chain_scan(task):
    return run_chain(*task)[0]


def self_test(out, template, shard, tag=""):
    """The whole chain on the template itself (no person's data) before a shard starts. Its two files are kept in
    logs/selftest<tag>_<shard>/t1/, to compare with the PC's run of the same image. True when it finishes."""
    folder = Path(out) / "logs" / f"selftest{tag}_{shard}"
    if folder.exists():
        shutil.rmtree(folder)
    status, tail = run_chain(template, folder / "t1", template)
    print(f"self-test (the whole chain on the template): {status}", flush=True)
    if tail:
        print(tail, flush=True)
    return status.startswith("done")


def chain(out, shard, of, workers, template, selection="selection.csv"):
    """Returns 0 when the shard is done, 1 when it is FAILED (no template, the self-test failed, more than half of
    its first EARLY_SCANS scans failed, or more than MAX_FAILED_SHARE of its scans failed)."""
    out, template = Path(os.path.abspath(out)), Path(os.path.abspath(template))
    if not template.is_file():
        print(f"CHAIN FAILED {shard}: no template at {template}", flush=True)
        return 1
    tag = tag_of(selection)
    rows = [r for i, r in enumerate(read_selection(out, selection)) if i % of == shard]
    tasks, owners = [], []
    for r in rows:
        for view in ("t1", "flair"):
            tasks.append((r[view], person_dir(out, r) / VIEW_DIR[view], template))
            owners.append((r, view))
    print(f"shard {shard} of {of}: {len(rows)} people, {len(tasks)} scans, {workers} workers", flush=True)
    log = out / "logs"
    log.mkdir(parents=True, exist_ok=True)
    if not self_test(out, template, shard, tag):
        print(f"CHAIN FAILED {shard}: the self-test failed", flush=True)
        return 1
    results, failed = Counter(), 0
    with ProcessPoolExecutor(workers) as pool, open(log / f"chain_failures{tag}_{shard}.tsv", "w") as fh:
        for i, ((r, view), res) in enumerate(zip(owners, pool.map(chain_scan, tasks, chunksize=1)), 1):
            results[(r["purpose"], res.split(":")[0] if res.startswith("failed") else res)] += 1
            if res.startswith("failed"):
                failed += 1
                fh.write(f"{r['folder']}\t{r['sub']}\t{r['ses']}\t{view}\t{res}\n")
                fh.flush()
            if i % 200 == 0:
                print(f"  {i} of {len(tasks)} scans: {dict(sorted(results.items()))}", flush=True)
            if i == EARLY_SCANS and 2 * failed > i:
                print(f"CHAIN FAILED {shard}: {failed} of the first {i} scans failed; stopping the shard", flush=True)
                pool.shutdown(wait=True, cancel_futures=True)
                return 1
    print(f"shard {shard}: {dict(sorted(results.items()))}", flush=True)
    if failed > MAX_FAILED_SHARE * len(tasks):
        print(f"CHAIN FAILED {shard}: {failed} of {len(tasks)} scans failed (more than {MAX_FAILED_SHARE:.0%})",
              flush=True)
        return 1
    print(f"CHAIN DONE {shard}", flush=True)
    return 0


def item_of(out, row):
    """The adni_bank item of one person (T1 = image, FLAIR = z_image, SynthStrip's masks), or None if unfinished."""
    base, item = person_dir(out, row), {"subject": f"{row['folder']}/{row['sub']}/{row['ses']}"}
    for view, (image_key, mask_key) in (("t1", ("image", "mask_image")), ("flair", ("z_image", "mask_z_image"))):
        folder, stem = base / VIEW_DIR[view], stem_of(row[view])
        if not view_done(folder, stem):
            return None
        stripped, mask = finals(stem)
        item[image_key], item[mask_key] = str(folder / stripped), str(folder / mask)
    return item


def reference_settings(reference):
    meta = json.loads((Path(reference) / "bank_meta.json").read_text())
    settings = {"bias_correction": meta["bias_correction"], "k": int(meta["block"]), "res": int(meta["res"]),
                "spacing": float(meta["spacing_mm"])}
    grid = meta["input_grid"]
    return settings, (tuple(grid["shape"]), np.round(np.asarray(grid["affine"], dtype=float), 3))


def build(out, purpose, folder, reference, workers, selection="selection.csv"):
    """adni_bank.py's QC rule and steps 1-4 for one purpose's people, as the train split of the bank ``folder``."""
    import nibabel as nib

    import adni_bank as AB

    settings, (shape, affine) = reference_settings(reference)
    rows = [r for r in read_selection(out, selection) if r["purpose"] == purpose]
    items, unfinished = [], Counter()
    for r in rows:
        item = item_of(out, r)
        if item is None:
            unfinished[r["folder"]] += 1
            continue
        items.append((r, item))
    got_shape, got_affine = AB.one_grid([it for _, it in items])
    if tuple(got_shape) != shape or not np.allclose(np.round(got_affine, 3), affine):
        raise SystemExit(f"{purpose}: the chain's grid {got_shape} differs from the reference bank's {shape}")
    spacing = [float(z) for z in nib.as_closest_canonical(nib.load(items[0][1]["image"])).header.get_zooms()[:3]]
    voxel_ml = float(np.prod(spacing)) / 1000
    with ProcessPoolExecutor(workers) as pool:
        measures = dict(pool.map(AB.qc, [(i, it, voxel_ml) for i, (_, it) in enumerate(items)], chunksize=8))
    root = Path(out) / folder
    root.mkdir(parents=True, exist_ok=True)
    table, kept = [], []
    for i, (r, it) in enumerate(items):
        m = measures[i]
        reasons = []
        if m["mask_dice"] < AB.BRAIN_DICE:
            reasons.append(f"mask Dice {m['mask_dice']:.3f} < {AB.BRAIN_DICE}")
        for view in AB.VIEWS:
            if m[f"mask_ml_{view}"] < AB.BRAIN_ML:
                reasons.append(f"{view} mask {m[f'mask_ml_{view}']:.0f} mL < {AB.BRAIN_ML:.0f}")
        row = -1 if reasons else len(kept)
        if not reasons:
            kept.append(i)
        table.append({"key": it["subject"], "folder": r["folder"], "rid": r["rid"], "bank_row": r["bank_row"],
                      "row": row, "excluded": int(bool(reasons)), "reason": "; ".join(reasons),
                      **{k: round(v, 4) for k, v in m.items()}})
    n = len(kept)
    if not n:
        raise SystemExit(f"{purpose}: no person passed QC")
    np.save(root / "train_ids.npy", np.asarray([items[i][1]["subject"] for i in kept], dtype=str))
    for view in AB.VIEWS:
        np.lib.format.open_memmap(root / f"train_{view}.npy", mode="w+", dtype=np.float16,
                                  shape=(n,) + (settings["res"],) * 3).flush()
    ordered = list(enumerate(items[i][1] for i in kept))
    jobs = [(str(root), "train", ordered[s: s + 8], settings) for s in range(0, n, 8)]
    cuts = {}
    with ProcessPoolExecutor(workers) as pool:
        for _, cut in pool.map(AB.export, jobs):
            cuts.update(cut)
    for t in table:
        if t["row"] >= 0:
            for view in AB.VIEWS:
                t[f"cut_ml_{view}"] = round(cuts[t["row"]][view], 2)
    with open(root / "manifest.csv", "w", newline="") as stream:
        fields = list(dict.fromkeys(k for t in table for k in t))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    per_folder = {}
    for t in table:
        c = per_folder.setdefault(t["folder"], {"finished": 0, "excluded": 0, "kept": 0})
        c["finished"] += 1
        c["excluded" if t["excluded"] else "kept"] += 1
    for f, k in unfinished.items():
        per_folder.setdefault(f, {"finished": 0, "excluded": 0, "kept": 0})["unfinished"] = k
    meta = {"purpose": purpose, "reference": str(reference), "settings": settings, "selected": len(rows),
            "unfinished": sum(unfinished.values()), "kept": n, "per_folder": per_folder,
            "exclusion": {"mask_dice_below": AB.BRAIN_DICE, "mask_ml_below": AB.BRAIN_ML},
            "largest_cut_ml": max((max(c.values()) for c in cuts.values()), default=0.0)}
    (root / "bank_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{purpose}: selected {len(rows)}, unfinished {sum(unfinished.values())}, kept {n}; per folder {per_folder}",
          flush=True)
    return meta


def bank(out, reference, workers, selection="selection.csv"):
    """Builds each purpose the selection holds (gate_p into gate_p/, extra into bank/); bank_counts.json keeps the
    other purposes' counts already there."""
    present = {r["purpose"] for r in read_selection(out, selection)}
    path = Path(out) / "bank_counts.json"
    metas = json.loads(path.read_text()) if path.exists() else {}
    metas.update({purpose: build(out, purpose, folder, reference, workers, selection)
                  for purpose, folder in (("gate_p", "gate_p"), ("extra", "bank")) if purpose in present})
    path.write_text(json.dumps(metas, indent=1))
    print("BANK DONE", flush=True)


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def arrays(t1key="t1"):
    return (f"train_{t1key}.npy", "train_flair.npy", f"train_{t1key}_res.npy", "train_flair_res.npy")


ARRAYS = arrays()


def bank_digest(root, t1key="t1"):
    """The extra bank's row count and one sha256 over its four training arrays' sha256s (T1, FLAIR, their residuals,
    in that order); the trainer copy prints the same pair."""
    names = arrays(t1key)
    shas = {name: sha256(Path(root) / name) for name in names}
    rows = {name: int(np.load(Path(root) / name, mmap_mode="r").shape[0]) for name in names}
    if len(set(rows.values())) != 1:
        raise SystemExit(f"the extra bank's arrays differ in rows: {rows}")
    combined = hashlib.sha256("".join(shas[name] for name in names).encode()).hexdigest()
    return next(iter(rows.values())), combined, shas


def brain_corr(a, b):
    """Pearson correlation of two bank rows over the voxels both hold (non-zero in both)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    both = (a != 0) & (b != 0)
    return float(np.corrcoef(a[both], b[both])[0, 1])


def gates(out, reference, manifest_path):
    out = Path(out)
    report = {}
    # Gate P: each gate-P row against the reference bank's rows of the same 20 people.
    if not (out / "gate_p" / "manifest.csv").exists():
        report["P"] = {"built": False, "pass": False, "note": "no gate-P bank (correction 2: its source is pending)"}
    else:
        report["P"] = gate_p(out, reference)
    gate_e(out, manifest_path, report)


def gate_p(out, reference):
    """Correction 4: no drawn person lost in the chain, at least 2 people in the gate-P bank, each own-best among them in
    both views, the median correlation at least GATE_P_MEDIAN; people the bank's QC rule drops are counted, with their
    Dice."""
    with open(out / "gate_p" / "manifest.csv", newline="") as stream:
        everyone = list(csv.DictReader(stream))
    drawn = {int(r["bank_row"]) for r in read_selection(out, GATE_P_SELECTION) if r["purpose"] == "gate_p"}
    seen = {int(t["bank_row"]) for t in everyone}
    if not seen <= drawn:
        raise SystemExit(f"gate P: {len(seen - drawn)} gate-P bank rows were never drawn")
    if any(int(t["row"]) < 0 and str(t["excluded"]) != "1" for t in everyone):
        raise SystemExit("gate P: a person left out of the gate-P bank other than by the QC rule")
    table = [t for t in everyone if int(t["row"]) >= 0]
    lost = [t for t in everyone if int(t["row"]) < 0]
    mine = [int(t["row"]) for t in table]
    theirs = [int(t["bank_row"]) for t in table]
    p = {"people": len(table), "drawn": len(drawn), "lost_chain": len(drawn - seen), "lost_qc": len(lost),
         "lost_qc_dice": sorted(round(float(t["mask_dice"]), 3) for t in lost)}
    if len(table) < 2:
        p.update({"pass": False, "built": True})
        return p
    for view in ("t1", "flair"):
        a = np.load(out / "gate_p" / f"train_{view}.npy", mmap_mode="r")
        b = np.load(Path(reference) / f"train_{view}.npy", mmap_mode="r")
        r = np.array([[brain_corr(a[i], b[j]) for j in theirs] for i in mine])
        own = np.diag(r)
        best = int(sum(int(np.argmax(r[k])) == k for k in range(len(mine))))
        p[view] = {"own_best": best, "median_own": round(float(np.median(own)), 4),
                   "min_own": round(float(own.min()), 4),
                   "median_other": round(float(np.median(r[~np.eye(len(mine), dtype=bool)])), 4)}
    p["pass"] = bool(p["lost_chain"] == 0 and all(
        p[v]["own_best"] == len(table) and p[v]["median_own"] >= GATE_P_MEDIAN for v in ("t1", "flair")))
    p["built"] = True
    return p


def gate_e(out, manifest_path, report):
    """Gate E: the extra bank's digest, and no extra person in the bank's manifest; writes gates.json."""
    rows, combined, shas = bank_digest(out / "bank")
    rids, _ = manifest_rids(manifest_path)
    with open(out / "bank" / "manifest.csv", newline="") as stream:
        extra = [t for t in csv.DictReader(stream) if int(t["row"]) >= 0]
    adni = [t for t in extra if t["folder"] in ADNI_FOLDERS]
    clash = sum(1 for t in adni if t["rid"] == "" or int(t["rid"]) in rids)
    other = sum(1 for t in extra if t["folder"] not in FOLDERS)
    report["E"] = {"rows": rows, "sha256": combined, "arrays": shas, "adni_rows": len(adni),
                   "cohort_rows": {f: sum(1 for t in extra if t["folder"] == f) for f in FOLDERS},
                   "adni_in_manifest": clash, "unknown_folder": other, "pass": bool(clash == 0 and other == 0)}
    (out / "gates.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    print("GATES DONE", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("out")
    s.add_argument("--amigo", default=AMIGO)
    s.add_argument("--manifest", required=True)
    s.add_argument("--visit1", required=True)
    c = sub.add_parser("chain")
    c.add_argument("out")
    c.add_argument("--shard", type=int, required=True)
    c.add_argument("--of", type=int, required=True)
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--template", required=True)
    c.add_argument("--selection", default="selection.csv")
    b = sub.add_parser("bank")
    b.add_argument("out")
    b.add_argument("--reference", required=True)
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--selection", default="selection.csv")
    d = sub.add_parser("gate_p_draw")
    d.add_argument("out")
    d.add_argument("--manifest", required=True)
    d.add_argument("--visit1", required=True)
    d.add_argument("--raw", required=True)
    g = sub.add_parser("gates")
    g.add_argument("out")
    g.add_argument("--reference", required=True)
    g.add_argument("--manifest", required=True)
    a = p.parse_args(argv)
    if a.cmd == "select":
        select(a.out, a.amigo, a.manifest, a.visit1)
    elif a.cmd == "chain":
        if not 0 <= a.shard < a.of:
            p.error("--shard must be in [0, --of)")
        return chain(a.out, a.shard, a.of, a.workers, a.template, a.selection)
    elif a.cmd == "bank":
        bank(a.out, a.reference, a.workers, a.selection)
    elif a.cmd == "gate_p_draw":
        gate_p_draw(a.out, a.manifest, a.visit1, a.raw)
    else:
        gates(a.out, a.reference, a.manifest)


if __name__ == "__main__":
    sys.exit(main())
