"""Stage 197 (rules in causal/stage197/NOTES.md, written 13 Dec 00:24 before any code or result): on ADNI, do warp
stretch maps read the medial temporal and deep grey unique parts that the scans' intensities miss (R197)? Stage 156's
step A readout on stage 156's anatomical crops of the stretch maps (stretch197.py; one view), against the T1 intensity
reads recomputed in the same job from stage 156's cached features.

Reused unchanged: stage 156's region_adni (load_work, column_groups, unique_parts, set_crops, step_a, read_crop, pcs,
bank_index) and stage 179's score179 (subjects_156, compare_step).

    python score197.py OUT.json --work WORK --bank BANK --maps MAPS --crops CROPS_ANAT.npz --cached156 SCORE156.json
        [--exports156 ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score197.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

OWN = (("MT", "MTL"), ("DG", "DGM"))
GAIN, VENT_CHECK, FLOORED_MAX = 0.05, 0.50, 0.001
VIEW = "STRETCH"
SPLITS = ("train", "val", "test")
CEILING_191 = {"MTL": 0.32, "DGM": 0.51}  # stage 191: group-median agreement of two segmenters, region-specific parts


def same_ids(bank, maps):
    for sp in SPLITS:
        a = np.load(Path(bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str)
        b = np.load(Path(maps) / f"{sp}_ids.npy", allow_pickle=True).astype(str)
        if a.shape != b.shape or (a != b).any():
            return False
    return True


def stretch_features(R, maps, masks, subjects, where, chunk=64):
    """Per crop: every subject's stretch-map voxels, 64 components fitted on the training subjects' maps and applied
    to stage 156's subjects (stage 156's pcs); and whether every map is finite inside the crop."""
    arrays = {sp: np.load(Path(maps) / f"{sp}_jac.npy", mmap_mode="r") for sp in SPLITS}
    parts = {sp: {c: [] for c in masks} for sp in SPLITS}
    for sp, arr in arrays.items():
        for start in range(0, len(arr), chunk):
            x = np.asarray(arr[start:start + chunk], np.float32)
            for c, m in masks.items():
                parts[sp][c].append(x[:, m])
    feats, finite = {}, {}
    for c in masks:
        per = {sp: np.concatenate(parts[sp][c]) for sp in SPLITS}
        finite[c] = all(bool(np.isfinite(v).all()) for v in per.values())
        if finite[c]:
            rows = np.stack([per[where[s][0]][where[s][1]] for s in subjects])
            feats[c] = R.pcs(per["train"], rows)
    return feats, finite


def summarize(stretch, intensity):
    """R197: each own pair's stretch read of its unique part against the T1 intensity read (and the lower view)."""
    pairs = {}
    for crop, g in OWN:
        st = stretch[crop]["unique"][g]
        t1 = intensity[crop]["T1"]["unique"][g]
        low = min(intensity[crop][v]["unique"][g] for v in intensity[crop])
        pairs[f"{crop}-{g}"] = {"stretch": st, "t1": t1, "lower": low, "gain": st - t1, "improves": st - t1 >= GAIN}
    up = [k for k, p in pairs.items() if p["improves"]]
    if len(up) == len(OWN):
        verdict = "the stretch maps read more of this anatomy"
    elif up:
        verdict = f"partly ({up[0]})"
    else:
        verdict = "they do not"
    return {"pairs": pairs, "verdict": verdict}


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S

    report = {"stage": 197, "part": "adni"}

    def stop(reason):
        report["stopped"] = reason
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(f"stage 197 stops: {reason}")

    work = Path(a.work)
    z, _, feats_cached, _ = R.load_work(work)
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    print(f"subjects: {len(subjects)}, stage 156's targets rebuilt exactly", flush=True)
    if not same_ids(a.bank, a.maps):
        stop("the stretch maps do not hold the bank's subjects in the bank's order")
    unique = R.unique_parts(z, groups, a.jobs)
    crops = R.set_crops("ANAT", feats_cached)
    anat = dict(np.load(a.crops))
    masks = {c: anat[c].astype(bool) for c in crops}
    voxels = {c: int(m.sum()) for c, m in masks.items()}
    cached = json.loads(Path(a.cached156).read_text())["sets"]["ANAT"]["step_a"]
    step_int, _ = R.step_a(feats_cached, crops, z, groups, voxels, a.jobs, unique)
    misses = S.compare_step(step_int, cached)
    if misses:
        stop(f"stage 156's ANAT step A does not recompute within .02: {misses[:5]}")
    print("intensity: stage 156's ANAT step A recomputed within .02", flush=True)
    where = R.bank_index(a.maps)
    feats, finite = stretch_features(R, a.maps, masks, subjects, where)
    report["finite"] = finite
    if not all(finite.values()):
        stop(f"a stretch map is not finite inside a crop: {[c for c, ok in finite.items() if not ok]}")
    q = json.loads((Path(a.maps) / "stretch197.json").read_text())
    floored = sum(q[sp]["floored_voxels"] for sp in SPLITS) / sum(q[sp]["brain_voxels"] for sp in SPLITS)
    report["floored_fraction"] = floored  # amendment A1: folds set to the floor, as a share of brain voxels
    if floored >= FLOORED_MAX:
        stop(f"too many folded voxels: {floored:.4%} of brain voxels (needs under {FLOORED_MAX:.1%})")
    rows = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(R.read_crop)(c, VIEW, feats[c], z, unique, groups, voxels[c]) for c in crops)
    stretch = {c: row for c, _, row in rows}
    print("stretch maps: step A read", flush=True)
    vent = stretch["V"]["raw"]["VENT"]
    report["checks"] = {"vent_raw_V": vent}
    if vent < VENT_CHECK:
        stop(f"the stretch maps do not track the anatomy: VENT raw from V {vent:.3f} (needs {VENT_CHECK})")
    maps = Path(a.maps)
    report.update(groups=list(groups), subjects=int(len(subjects)), crops=crops, voxels=voxels, stretch=stretch,
                  intensity=step_int["regions"], ceiling_191=CEILING_191,
                  quality=json.loads((maps / "stretch197.json").read_text()) if (maps / "stretch197.json").exists()
                  else None)
    report["r197"] = summarize(stretch, step_int["regions"])
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"R197: {report['r197']['verdict']}", flush=True)
    return report


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 197: stopped: {rep['stopped']}\n"
    else:
        st, it, groups = rep["stretch"], rep["intensity"], rep["groups"]
        lines = [f"== Stage 197, ADNI: stage 156's anatomical crops read from warp stretch maps (2 mm T1, log Jacobian "
                 f"of a nonlinear registration to a population template); {rep['subjects']} subjects",
                 f"-- checks: subjects rebuilt; stage 156's ANAT step A recomputed within .02; every map finite; "
                 f"folded voxels {rep['floored_fraction']:.4%} of brain voxels (needs under {FLOORED_MAX:.1%}); VENT "
                 f"raw from V {rep['checks']['vent_raw_V']:.2f} (needs {VENT_CHECK:.2f})"]
        q = rep.get("quality")
        if q:
            lines.append("-- registration: median correlation with the template, unwarped -> warped: " + "; ".join(
                f"{sp} {q[sp]['corr_before']:.3f} -> {q[sp]['corr_after']:.3f}" for sp in SPLITS if sp in q))
        lines.append("-- unique parts: stretch maps | T1 intensity | lower-view intensity")
        lines.append(f"   {'crop':5s}" + "".join(f"{g:>20s}" for g in groups))
        for c in rep["crops"]:
            lines.append(f"   {c:5s}" + "".join(
                f"{st[c]['unique'][g]:+7.2f}|{it[c]['T1']['unique'][g]:+.2f}|"
                f"{min(it[c][v]['unique'][g] for v in it[c]):+.2f}" for g in groups))
        lines.append("-- raw measures: stretch maps | T1 intensity")
        for c in rep["crops"]:
            lines.append(f"   {c:5s}" + "".join(
                f"{st[c]['raw'][g]:+12.2f}|{it[c]['T1']['raw'][g]:+.2f}" for g in groups))
        r = rep["r197"]
        for k, p in r["pairs"].items():
            g = k.split("-")[1]
            lines.append(f"rule R197 {k}: stretch {p['stretch']:+.2f}, T1 intensity {p['t1']:+.2f} (lower view "
                         f"{p['lower']:+.2f}), gain {p['gain']:+.2f} -> {'improves' if p['improves'] else 'no'}; "
                         f"two segmenters agree at {rep['ceiling_191'][g]:.2f} (stage 191)")
        lines.append(f"rule R197: {r['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")
    return text


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        return rules(a.out, a.summary)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--work", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--maps", required=True)
    p.add_argument("--crops", required=True)
    p.add_argument("--cached156", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    sys.exit(main())
