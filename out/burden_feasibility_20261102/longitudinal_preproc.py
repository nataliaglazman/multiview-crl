"""Preprocess the longitudinal sessions (LONGITUDINAL_PROPOSAL.md section 0) with the stored chain, but with CPU
registration for both visits: dcm2niix 1.0.20211006, RAS, reg_aladin -rigOnly to MNI and reg_resample, BET -f 0.5 -g 0,
SynthStrip 1.6 on BET's output.

  manifest  writes /data/natalia/longitudinal/manifest.csv (visit 2: the picked sessions' downloaded series; visit 1:
            the bank's own T1 and FLAIR of the same subjects, reconverted from the raw DICOMs)
  run       runs the stages in order for every manifest row, skipping outputs that already exist
  select    applies the bank's exclusion rule to every T1/FLAIR pair and picks one pair per session
            (selected.csv)

Layout: /data/natalia/longitudinal/<visit>/<stage>/<key>/<t1|t2>/<image>/ with key = subject for visit 1 and
subject__YYYYMMDD for visit 2. Every output is written to a temporary name and renamed, so a stopped run resumes.
Prints counts only.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adni_anchors  # noqa: E402
import longitudinal_ida_ids as ida  # noqa: E402

ROOT = Path("/data/natalia/longitudinal")
DOWNLOAD = ROOT / "ADNI"
MANIFEST = ROOT / "manifest.csv"
DCM2NIIX = "/home/ng24/projects/mri_preproc/dcm2niix-1.0.20211006/root/usr/bin/dcm2niix"
REG_ALADIN = "/usr/local/bin/reg_aladin"
REG_RESAMPLE = "/usr/local/bin/reg_resample"
MNI = "/home/ng24/projects/mri_preproc/mni/icbm_avg_152_t1_tal_lin.nii"
FSLDIR = "/home/ng24/fsl"
SYNTHSTRIP = "freesurfer/synthstrip:1.6"
STAGES = ("nifti", "reorient", "registered", "stripped", "masks")
SUFFIX = {"nifti": ".nii", "reorient": "_RAS.nii.gz", "registered": "_RAS.nii.gz", "stripped": "_RAS_brain.nii.gz"}


def series_key(name):
    """(normalized description, series digits) of a file name, ignoring dcm2niix's collision letters."""
    m = adni_anchors.NAME.match(re.sub(r"(_RAS)?(_brain.*)?\.nii(\.gz)?$", "", name) + "_RAS.nii.gz")
    return None if m is None else (adni_anchors.normalized(m["description"]), re.sub(r"\D", "", m["series"]))


def build_manifest(export_path):
    by, export = ida.load_tables(), ida.load_export(export_path)
    picks, _ = ida.groups(by)
    final = ida.final_picks(by, export, picks)
    index = {p.name.lstrip("I"): p for p in DOWNLOAD.glob("*/*/*/I*") if p.is_dir()}
    rows, c = [], Counter()
    for s, rule, o, im in final:
        key = f"{s}__{o['date']:%Y%m%d}"
        views = {}
        for view in ("t1", "flair"):
            got = [i for i in im[view] if i in index]
            if not got:
                got = [i for i in ida.export_ids(export, s, o["date"])[view] if i in index]
                c[f"visit 2 {view}: replaced by another series of the day"] += bool(got)
            views[view] = got
        if not all(views.values()):
            c["visit 2 sessions dropped (a view was not downloaded)"] += 1
            continue
        c[f"visit 2 sessions: {rule}"] += 1
        for view, got in views.items():
            for i in got:
                rows.append(dict(visit="visit2", key=key, subject=s, rule=rule, date=f"{o['date']:%Y-%m-%d}",
                                 view=view, image=f"I{i}", source=str(index[i]), match=""))
    for s in sorted({r["subject"] for r in rows}):
        ids = adni_anchors.scan_identity(s, ida.REGISTERED, ida.RAW)
        series = adni_anchors.raw_series(s, ida.RAW)
        if not (ids["t1"] and ids["flair"]):
            c["visit 1 subjects whose stored scan cannot be identified"] += 1
            continue
        for view in ("t1", "flair"):
            stored = ids[view]["file"]
            want = series_key(stored)
            folders = []
            for i, (desc, day) in series.items():
                if day != ids[view]["date"] or not adni_anchors.KINDS[view].search(desc):
                    continue
                if view == "t1" and adni_anchors.KINDS["flair"].search(desc):
                    continue
                found = [p for root in ida.RAW for p in (Path(root) / s / desc).glob(f"{day}*/{i}") if p.is_dir()]
                folders += [str(found[0])] if found else []
            c["visit 1 views"] += 1
            rows.append(dict(visit="visit1", key=s, subject=s, rule="", date=ids[view]["date"], view=view,
                             image="stored", source=";".join(folders), match=f"{stored}|{want[0]}|{want[1]}"))
    pd.DataFrame(rows).to_csv(MANIFEST, index=False)
    for k in sorted(c):
        print(f"{k}: {c[k]}")
    print(f"manifest rows: {len(rows)} ({MANIFEST})")


def clean(description):
    """The stored files' naming: the IDA series description, runs of underscores collapsed."""
    return re.sub(r"_+", "_", description).strip("_")


def ready(path):
    return path.is_dir() and any(path.iterdir())


def stage_dir(row, stage):
    folder = "t1" if row["view"] == "t1" else "t2"
    return ROOT / row["visit"] / stage / row["key"] / folder / row["image"]


def done(path, suffix=None):
    return path.is_dir() and any(f.name.endswith(suffix) for f in path.iterdir()) if suffix else path.is_dir()


def publish(tmp, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, out)


def run_nifti(row):
    out = stage_dir(row, "nifti")
    if done(out):
        return "skipped"
    tmp = Path(tempfile.mkdtemp(dir=ROOT, prefix=".tmp_"))
    sources = row["source"].split(";") if isinstance(row["source"], str) and row["source"] else []
    for n, src in enumerate(sources):
        d = tmp / f"src{n}"
        d.mkdir()
        r = subprocess.run([DCM2NIIX, "-f", f"{row['subject']}_%p_%s", "-o", str(d), src], capture_output=True, text=True)
        if r.returncode != 0:
            shutil.rmtree(tmp)
            return f"failed: dcm2niix exit {r.returncode}"
    keep = tmp / "keep"
    keep.mkdir()
    for n, src in enumerate(sources):
        for f in sorted((tmp / f"src{n}").glob("*.nii")):
            key = series_key(f.name)
            if row["visit"] == "visit1" and (key is None or key[1] != row["match"].split("|")[2]):
                continue
            m = re.search(r"_(\d+[a-z]?)\.nii$", f.name)
            name = f"{row['subject']}_{clean(Path(src).parts[-3])}_{m[1]}" if m else f.name[:-4]
            for g, ext in ((f, ".nii"), (f.with_suffix(".json"), ".json")):
                if g.exists() and not (keep / f"{name}{ext}").exists():
                    shutil.move(str(g), keep / f"{name}{ext}")
    n = len(list(keep.glob("*.nii")))
    if n == 0:
        shutil.rmtree(tmp)
        return "failed: no matching series"
    publish(keep, out)
    shutil.rmtree(tmp)
    return f"converted {n} file{'s' if n > 1 else ''}"


def run_reorient(row):
    import nibabel as nib

    src, out = stage_dir(row, "nifti"), stage_dir(row, "reorient")
    if done(out):
        return "skipped"
    if not ready(src):
        return "failed: no nifti input"
    tmp = Path(tempfile.mkdtemp(dir=ROOT, prefix=".tmp_"))
    for f in sorted(src.glob("*.nii")):
        nib.save(nib.as_closest_canonical(nib.load(f)), tmp / f"{f.name[:-4]}_RAS.nii.gz")
    publish(tmp, out)
    return "reoriented"


def run_registered(row):
    src, out = stage_dir(row, "reorient"), stage_dir(row, "registered")
    if done(out):
        return "skipped"
    if not ready(src):
        return "failed: no reorient input"
    tmp = Path(tempfile.mkdtemp(dir=ROOT, prefix=".tmp_"))
    env = dict(os.environ, OMP_NUM_THREADS="1")
    for f in sorted(src.glob("*_RAS.nii.gz")):
        res, aff = tmp / f.name, tmp / (f.name[: -len(".nii.gz")] + "_aff.txt")
        for cmd in ([REG_ALADIN, "-aff", aff, "-flo", f, "-nac", "-omp", "1", "-platf", "0", "-ref", MNI, "-res", res,
                     "-rigOnly"],
                    [REG_RESAMPLE, "-flo", f, "-inter", "1", "-omp", "1", "-ref", MNI, "-trans", aff, "-res", res]):
            r = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, env=env, cwd=tmp)
            if r.returncode != 0:
                shutil.rmtree(tmp)
                return f"failed: {Path(cmd[0]).name} exit {r.returncode}"
    publish(tmp, out)
    return "registered"


def run_stripped(row):
    src, out = stage_dir(row, "registered"), stage_dir(row, "stripped")
    if done(out):
        return "skipped"
    if not ready(src):
        return "failed: no registered input"
    tmp = Path(tempfile.mkdtemp(dir=ROOT, prefix=".tmp_"))
    env = dict(os.environ, FSLDIR=FSLDIR, FSLOUTPUTTYPE="NIFTI_GZ", PATH=f"{FSLDIR}/share/fsl/bin:{FSLDIR}/bin:" + os.environ["PATH"])
    for f in sorted(src.glob("*_RAS.nii.gz")):
        r = subprocess.run([f"{FSLDIR}/bin/bet", f, tmp / f"{f.name[:-7]}_brain", "-f", "0.5", "-g", "0"],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            shutil.rmtree(tmp)
            return f"failed: bet exit {r.returncode}"
    publish(tmp, out)
    return "stripped"


def run_masks(row):
    src, out = stage_dir(row, "stripped"), stage_dir(row, "masks")
    if done(out):
        return "skipped"
    if not ready(src):
        return "failed: no stripped input"
    tmp = Path(tempfile.mkdtemp(dir=ROOT, prefix=".tmp_"))
    for f in sorted(src.glob("*_brain.nii.gz")):
        stem = f.name[: -len(".nii.gz")]
        cmd = ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{ROOT}:/work", SYNTHSTRIP,
               "-i", f"/work/{f.relative_to(ROOT)}", "-o", f"/work/{tmp.relative_to(ROOT)}/{stem}_stripped.nii.gz",
               "-m", f"/work/{tmp.relative_to(ROOT)}/{stem}_mask.nii.gz"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            shutil.rmtree(tmp)
            return f"failed: synthstrip exit {r.returncode}"
    publish(tmp, out)
    return "masked"


RUNNERS = {"nifti": run_nifti, "reorient": run_reorient, "registered": run_registered, "stripped": run_stripped,
           "masks": run_masks}
WORKERS = {"nifti": 12, "reorient": 12, "registered": 14, "stripped": 12, "masks": 3}


def run(stages, keys, workers):
    rows = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False)
    if keys:
        rows = rows[rows["subject"].isin(keys)]
    rows = rows.to_dict("records")
    for stage in stages:
        with ProcessPoolExecutor(workers or WORKERS[stage]) as pool:
            results = list(pool.map(RUNNERS[stage], rows, chunksize=1))
        log = ROOT / "logs"
        log.mkdir(exist_ok=True)
        with open(log / f"{stage}.log", "a") as fh:
            for row, res in zip(rows, results):
                if res.startswith("failed"):
                    fh.write(f"{row['visit']}\t{row['key']}\t{row['view']}\t{row['image']}\t{res}\n")
        counts = Counter((r["visit"], res) for r, res in zip(rows, results))
        print(stage, dict(sorted(counts.items())), flush=True)


BRAIN_DICE = 0.9
BRAIN_ML = 300.0


def mask_of(row):
    found = sorted(stage_dir(row, "masks").glob("*_brain_mask.nii.gz"))
    if len(found) > 1:  # dcm2niix split one series (e.g. a Philips M_FFE copy): the file without a letter suffix
        found = [f for f in found if not re.search(r"_\d+[a-z]_RAS_brain_mask", f.name)]
    return found[0] if len(found) == 1 else None


def pair_qc(paths):
    import nibabel as nib
    import numpy as np

    imgs = [nib.load(p) for p in paths]
    masks = [i.get_fdata() > 0.5 for i in imgs]
    voxel_ml = [float(np.prod(i.header.get_zooms()[:3])) / 1000 for i in imgs]
    ml = [float(m.sum()) * v for m, v in zip(masks, voxel_ml)]
    dice = 2 * float((masks[0] & masks[1]).sum()) / max(float(masks[0].sum() + masks[1].sum()), 1.0)
    return ml[0], ml[1], dice


def image_number(image):
    return int(image[1:]) if image.startswith("I") else 0


def select(workers):
    """Every T1/FLAIR pair of a session through the bank's exclusion rule (mask Dice >= BRAIN_DICE, each mask >=
    BRAIN_ML mL); of the passing pairs, the one with the highest image IDs. Writes selected.csv; prints counts."""
    rows = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False).to_dict("records")
    sessions = {}
    for row in rows:
        sessions.setdefault((row["visit"], row["key"], row["subject"]), {"t1": [], "flair": []})[row["view"]].append(row)
    jobs = []
    for sk, views in sessions.items():
        for a in views["t1"]:
            for b in views["flair"]:
                jobs.append((sk, a, b, mask_of(a), mask_of(b)))
    ready_jobs = [j for j in jobs if j[3] and j[4]]
    with ProcessPoolExecutor(workers or 8) as pool:
        measured = dict(zip([id(j) for j in ready_jobs], pool.map(pair_qc, [(j[3], j[4]) for j in ready_jobs], chunksize=4)))
    out, counts = [], Counter()
    for sk in sessions:
        cands = [j for j in jobs if j[0] == sk]
        scored = []
        for j in cands:
            if id(j) not in measured:
                continue
            ml1, ml2, dice = measured[id(j)]
            scored.append((dice >= BRAIN_DICE and ml1 >= BRAIN_ML and ml2 >= BRAIN_ML, j, ml1, ml2, dice))
        passing = [s for s in scored if s[0]]
        if not scored:
            status = "no masks"
        elif not passing:
            status = "excluded"
        else:
            status = "kept"
        best = max(passing or scored, key=lambda s: (image_number(s[1][1]["image"]), image_number(s[1][2]["image"]))) if scored else None
        counts[(sk[0], status, "repeat" if len(cands) > 1 else "single")] += 1
        out.append({"visit": sk[0], "key": sk[1], "subject": sk[2], "rule": cands[0][1]["rule"] if cands else "",
                    "status": status, "pairs": len(cands), "passing": len(passing),
                    "t1": best[1][1]["image"] if best else "", "flair": best[1][2]["image"] if best else "",
                    "t1_mask": str(best[1][3]) if best else "", "flair_mask": str(best[1][4]) if best else "",
                    "mask_ml_t1": round(best[2], 1) if best else "", "mask_ml_flair": round(best[3], 1) if best else "",
                    "mask_dice": round(best[4], 4) if best else ""})
    table = pd.DataFrame(out)
    v1 = set(table.query("visit == 'visit1' and status == 'kept'")["subject"])
    table["usable"] = (table["status"] == "kept") & table["subject"].isin(v1)
    table.to_csv(ROOT / "selected.csv", index=False)
    for k, n in sorted(counts.items()):
        print(*k, n)
    v2 = table[table["visit"] == "visit2"]
    print("visit2 sessions usable (both visits kept):", int(v2["usable"].sum()), "of", len(v2))
    print(v2[v2["usable"]].groupby("rule").size().to_dict())
    print("visit2 Dice quantiles", v2["mask_dice"].replace("", float("nan")).astype(float).quantile([0, .01, .5]).round(3).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("export")
    r = sub.add_parser("run")
    r.add_argument("--stages", default=",".join(STAGES))
    r.add_argument("--subjects-file", help="only these subjects (one per line), for a test")
    r.add_argument("--workers", type=int)
    q = sub.add_parser("select")
    q.add_argument("--workers", type=int)
    args = ap.parse_args()
    if args.cmd == "manifest":
        build_manifest(args.export)
    elif args.cmd == "select":
        select(args.workers)
    else:
        keys = Path(args.subjects_file).read_text().split() if args.subjects_file else None
        run(args.stages.split(","), keys, args.workers)


if __name__ == "__main__":
    main()
