"""Stage 191's check, on the cluster (rules in causal/stage191/NOTES.md): rule R191, does a second segmentation
(SynthSeg, Neuromorphometrics labels) agree with FreeSurfer on each structure's region-specific part? Only aggregates
leave the cluster (score.json, checked for subject IDs by the job).

Reused unchanged: stage 156's region_adni (GROUPS, column_groups, residualized, bank_index, load_work) and crop_gate
(residual, standardized); stage 179's score179.subjects_156. Copied unchanged from stage 165's crop_readout.py
(2a684efb7e27): to_bank, seg_summary and its grid, affine and Dice line.

Per matched column: FreeSurfer's target z and the label's log 1 mm voxel count (acquisition-residualized and
standardized, as z was built), each minus its cross-fitted kernel-ridge prediction from every other group's FreeSurfer
columns (crop_gate.residual, the same folds); agreement = r^2 between the two. A group's agreement is the median over
its matched columns. R191: VENT (the control) at least .25, or the check cannot be read; MTL and DGM each at least .25
real, below .10 mostly tool-specific, else partly. ASYM's whole-measure agreement is described only.

    python score191.py OUT_JSON --work W --bank BANK_96 --segs SEGS [stage 156's inputs, as stage 179's job passes
                       them] [--jobs 16]
    python score191.py rules OUT_JSON [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REAL, NOISE, CONTROL = 0.25, 0.10, 0.25
RULE_GROUPS = ("MTL", "DGM")
MIN_USABLE = 100
MATCH = {  # FreeSurfer column -> Neuromorphometrics label (the rules, 12 Dec 09:42)
    "VENT": {"ST37SV": 52, "ST96SV": 51, "ST30SV": 50, "ST89SV": 49, "ST127SV": 4, "ST9SV": 11},
    "MTL": {"ST29SV": 48, "ST88SV": 47, "ST12SV": 32, "ST71SV": 31, "ST24CV": 117, "ST83CV": 116, "ST44CV": 171,
            "ST103CV": 170},
    "DGM": {"ST61SV": 60, "ST120SV": 59, "ST16SV": 37, "ST75SV": 36, "ST53SV": 58, "ST112SV": 57, "ST42SV": 56,
            "ST101SV": 55},
}
ASYM_MATCH = {("ST29SV", "ST88SV"): (48, 47), ("ST37SV", "ST96SV"): (52, 51)}

# --- copied unchanged from stage 165's crop_readout.py (2a684efb7e27) -------------------------------------------------
SEG_GRID = (181, 217, 181)
SEG_AFFINE = np.array([[1.0, 0, 0, -90], [0, 1.0, 0, -126], [0, 0, 1.0, -72], [0, 0, 0, 1]])
SEG_DICE = 0.80


def to_bank(binary):
    """A 1 mm map on the bank's 2 mm 96^3 grid, as stage 156's crops.to_bank: each 2^3 block's mean, the centre box."""
    import adni_bank as B

    mean, _ = B.block_mean(np.asarray(binary, np.float32), np.ones(binary.shape, bool), 2)
    return B.centre_box(mean, 96)


def seg_summary(path, sets, bank, split, row):
    """From one subject's segmentation: each crop's own centroid on the 2 mm grid (labels' blocks at least half
    labelled), the labelled region's Dice with the T1's brain, and every label's 1 mm voxel count. None if unusable."""
    import nibabel as nib

    if not Path(path).exists():
        return None
    img = nib.load(str(path))
    if img.shape != SEG_GRID or not np.allclose(img.affine, SEG_AFFINE):
        return None
    lab = np.asarray(img.dataobj).astype(np.int32)
    counts = np.bincount(lab.ravel(), minlength=256)[:256]
    lut = np.zeros(max(256, lab.max() + 1), np.int16)
    order = list(sets)
    for j, c in enumerate(order):
        lut[sets[c]] = j + 1
    which = lut[lab]
    centroids = {}
    for j, c in enumerate(order):
        m = to_bank(which == j + 1) >= 0.5
        centroids[c] = np.argwhere(m).mean(0) if m.any() else np.full(3, np.nan)
    labelled = to_bank(lab != 0) >= 0.5
    brain = np.asarray(np.load(Path(bank) / f"{split}_t1.npy", mmap_mode="r")[row]) != 0
    dice = float(2 * (labelled & brain).sum() / max(labelled.sum() + brain.sum(), 1))
    return {"centroids": centroids, "dice": dice, "counts": counts}
# ---------------------------------------------------------------------------------------------------------------------


def columns(R):
    """Each matched column: (group, name, index in z, the segmentation's recipe)."""
    idx, j = {}, 0
    for g, items in R.GROUPS.items():
        for kind, what in items:
            idx[(g, kind, what if isinstance(what, str) else tuple(what))] = j
            j += 1
    out = [(g, code, idx[(g, "log", code)], ("log", lab)) for g, m in MATCH.items() for code, lab in m.items()]
    out += [("ASYM", f"{l}/{r}", idx[("ASYM", "asym", (l, r))], ("asym", labs)) for (l, r), labs in ASYM_MATCH.items()]
    return out


def seg_value(counts, recipe):
    kind, what = recipe
    if kind == "log":
        return float(np.log1p(counts[what]))
    left, right = float(counts[what[0]]), float(counts[what[1]])
    return (left - right) / (left + right) if left + right > 0 else np.nan


def r2(a, b):
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def verdict(value):
    if value >= REAL:
        return "real: a second tool measures the region-specific part, and the image codes miss it"
    if value < NOISE:
        return "mostly tool-specific: a second tool does not reproduce it"
    return "partly"


def summarize(rep):
    by = {}
    for row in rep["columns"]:
        by.setdefault(row["group"], []).append(row)
    groups = {g: {"unique": float(np.median([r["unique_r2"] for r in rows])),
                  "whole": float(np.median([r["whole_r2"] for r in rows])), "n": len(rows)} for g, rows in by.items()}
    control = groups["VENT"]["unique"] >= CONTROL
    verdicts = {g: (verdict(groups[g]["unique"]) if control else "not read (the control fails)") for g in RULE_GROUPS}
    return {"groups": groups, "control": control, "verdicts": verdicts}


def score(out, a):
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R
    import score179 as S

    work = Path(a.work)
    z, _, _, d = R.load_work(work)
    acq = np.asarray(d["acq"], np.float64)
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        raise SystemExit(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    print(f"subjects: {len(subjects)}, stage 156's targets rebuilt exactly", flush=True)
    where = R.bank_index(a.bank)
    summ = Parallel(n_jobs=a.jobs, backend="loky", batch_size=8)(
        delayed(seg_summary)(Path(a.segs) / s / f"{s}_seg.nii.gz", {}, a.bank, *where[s]) for s in subjects)
    found = [x for x in summ if x is not None]
    usable = [i for i, x in enumerate(summ) if x is not None and x["dice"] >= SEG_DICE]
    seg_facts = {"subjects": int(len(subjects)), "found": len(found), "usable": len(usable),
                 "dice_median": float(np.median([x["dice"] for x in found])) if found else None}
    print(f"segmentations: {seg_facts}", flush=True)
    if len(usable) < MIN_USABLE:
        raise SystemExit(f"too few usable segmentations ({len(usable)})")
    cols = columns(R)
    seg = np.array([[seg_value(summ[i]["counts"], recipe) for *_, recipe in cols] for i in usable], np.float64)
    zeros = {f"{g} {name}": int(sum(summ[i]["counts"][rec[1]] == 0 for i in usable))
             for g, name, _, rec in cols if rec[0] == "log"}
    if not np.isfinite(seg).all():
        raise SystemExit("a segmentation value is not finite")
    zu, acqu = z[usable], acq[usable]
    seg = G.standardized(R.residualized(seg, acqu))
    tasks = []
    for k, (g, _, j, _) in enumerate(cols):
        others = [c for c in range(z.shape[1]) if c not in groups[g]]
        tasks += [(zu[:, j], zu[:, others]), (seg[:, k], zu[:, others])]
    res = Parallel(n_jobs=a.jobs, backend="loky")(delayed(G.residual)(t, o) for t, o in tasks)
    rows = []
    for k, (g, name, j, rec) in enumerate(cols):
        rows.append({"group": g, "column": name, "label": list(np.atleast_1d(rec[1]).tolist()),
                     "unique_r2": r2(res[2 * k], res[2 * k + 1]), "whole_r2": r2(zu[:, j], seg[:, k])})
    rep = {"stage": "191", "part": "adni", "segmentations": seg_facts, "zero_counts": zeros, "columns": rows}
    rep["r191"] = summarize(rep)
    text = json.dumps(rep, indent=1)
    if R.SUBJECT_ID.search(text):
        raise SystemExit("the report holds something shaped like a subject ID")
    Path(out).write_text(text + "\n")
    print(f"R191: control {'passes' if rep['r191']['control'] else 'fails'}; {rep['r191']['verdicts']}", flush=True)
    return rep


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    sm = summarize(rep)
    sf = rep["segmentations"]
    lines = [f"stage 191, ADNI: does SynthSeg agree with FreeSurfer on each structure's region-specific part? "
             f"{sf['usable']} subjects with a usable segmentation (of {sf['subjects']}; {sf['found']} found; median "
             f"Dice {sf['dice_median']:.3f})"]
    lines.append("-- per column: group column (label) | region-specific r2 | whole-measure r2")
    for r in rep["columns"]:
        lines.append(f"  {r['group']:4s} {r['column']:15s} ({'/'.join(map(str, r['label']))}) | {r['unique_r2']:.2f} | "
                     f"{r['whole_r2']:.2f}")
    for g, v in sm["groups"].items():
        lines.append(f"  {g}: median region-specific r2 {v['unique']:.2f}, whole-measure r2 {v['whole']:.2f} "
                     f"({v['n']} columns)")
    lines.append(f"rule R191 control (VENT region-specific >= {CONTROL}): "
                 f"{'passes' if sm['control'] else 'fails: the check cannot be read'}")
    for g, v in sm["verdicts"].items():
        lines.append(f"rule R191, {g}: {sm['groups'][g]['unique']:.2f}: {v}")
    lines.append("-- described: ASYM (its region-specific part is near zero by construction): whole-measure r2 "
                 f"{sm['groups']['ASYM']['whole']:.2f}; zero label counts: "
                 + (", ".join(f"{k} {v}" for k, v in rep["zero_counts"].items() if v) or "none"))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out", type=Path)
        p.add_argument("--summary", type=Path)
        a = p.parse_args(argv)
        return rules(a.out, a.summary)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--work", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--segs", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    sys.exit(main())
