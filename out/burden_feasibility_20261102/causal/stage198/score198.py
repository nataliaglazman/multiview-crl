"""Stage 198 (rules in causal/stage198/NOTES.md, written 13 Dec 08:24 before any code or result): on ADNI, do label-free
tissue counts per crop read the medial temporal and deep grey unique parts that the crops' intensity components miss
(R198)? Each 2 mm T1 scan's brain intensities get a three-class Gaussian mixture (fluid, grey, white), and each crop's
features are the sums of the three posteriors inside it. Stage 156's step A readout on those, against the T1 intensity
components recomputed in the same job from stage 156's cached features.

Reused unchanged: stage 156's region_adni (load_work, column_groups, unique_parts, set_crops, step_a, read_crop,
bank_index) and stage 179's score179 (subjects_156, compare_step).

    python score198.py OUT.json --work WORK --bank BANK --crops CROPS_ANAT.npz --cached156 SCORE156.json
        [--exports156 ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score198.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

OWN = (("MT", "MTL"), ("DG", "DGM"))
GAIN, VENT_CHECK = 0.05, 0.50
DILATE = 2
CLASSES = ("fluid", "grey", "white")
CEILING_191 = {"MTL": 0.32, "DGM": 0.51}  # stage 191: group-median agreement of two segmenters, region-specific parts


def tissue_counts(x, masks):
    """One stored scan: a three-class Gaussian mixture of its brain voxels' intensities (amendment A1: k-means starts,
    5 of them, seed 0), classes ordered by mean; each mask's sum of each class's posteriors. Returns (counts: masks x 3,
    converged, the class means)."""
    from sklearn.mixture import GaussianMixture

    x = np.asarray(x, np.float32)
    brain = x != 0
    v = x[brain].reshape(-1, 1).astype(np.float64)
    gm = GaussianMixture(3, n_init=5, random_state=0, max_iter=500, tol=1e-4).fit(v)
    order = np.argsort(gm.means_[:, 0])
    post = np.zeros(x.shape + (3,), np.float32)
    post[brain] = gm.predict_proba(v)[:, order]
    counts = np.array([post[m].sum(0) for m in masks], np.float64)
    return counts, bool(gm.converged_), gm.means_[order, 0]


def _counts_of(bank, split, i, masks):
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    x = np.load(Path(bank) / f"{split}_t1.npy", mmap_mode="r")[i]
    return tissue_counts(x, masks)


def all_counts(bank, masks, subjects, where, jobs):
    """Every subject's counts in every mask: (subjects, masks, 3); and whether each mixture converged."""
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=jobs, backend="loky", batch_size=8)(
        delayed(_counts_of)(bank, *where[s], masks) for s in subjects)
    counts = np.stack([r[0] for r in rows])
    converged = np.array([r[1] for r in rows])
    means = np.stack([r[2] for r in rows])
    return counts, converged, means


def summarize(counts_reads, intensity):
    """R198: each own pair's count read of its unique part against the T1 intensity read (and the lower view)."""
    pairs = {}
    for crop, g in OWN:
        ct = counts_reads[crop]["unique"][g]
        t1 = intensity[crop]["T1"]["unique"][g]
        low = min(intensity[crop][v]["unique"][g] for v in intensity[crop])
        pairs[f"{crop}-{g}"] = {"counts": ct, "t1": t1, "lower": low, "gain": ct - t1, "improves": ct - t1 >= GAIN}
    up = [k for k, p in pairs.items() if p["improves"]]
    if len(up) == len(OWN):
        verdict = "counting reads more of this anatomy"
    elif up:
        verdict = f"partly ({up[0]})"
    else:
        verdict = "it does not"
    return {"pairs": pairs, "verdict": verdict}


def score(out, a):
    from joblib import Parallel, delayed
    from scipy import ndimage

    import region_adni as R
    import score179 as S

    report = {"stage": 198, "part": "adni"}

    def stop(reason):
        report["stopped"] = reason
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(f"stage 198 stops: {reason}")

    z, _, feats_cached, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    print(f"subjects: {len(subjects)}, stage 156's targets rebuilt exactly", flush=True)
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
    wide = {c: ndimage.binary_dilation(m, iterations=DILATE) for c, m in masks.items()}
    names = [c for c in crops] + [f"{c}+" for c in crops]
    where = R.bank_index(a.bank)
    counts, converged, means = all_counts(a.bank, [masks[c] for c in crops] + [wide[c] for c in crops], subjects,
                                          where, a.jobs)
    report["mixtures"] = {"converged": int(converged.sum()), "of": int(len(converged)),
                          "median_means": {k: float(np.median(means[:, j])) for j, k in enumerate(CLASSES)}}
    print(f"mixtures: {int(converged.sum())} of {len(converged)} converged", flush=True)
    if not converged.all():
        stop(f"{int((~converged).sum())} scans' mixtures did not converge")
    feats = {n: counts[:, j, :] for j, n in enumerate(names)}
    rows = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(R.read_crop)(n, "COUNT", feats[n], z, unique, groups, int(voxels[n.rstrip("+")])) for n in names)
    reads = {n: row for n, _, row in rows}
    print("counts: step A read", flush=True)
    vent = reads["V"]["raw"]["VENT"]
    report["checks"] = {"vent_raw_V": vent}
    if vent < VENT_CHECK:
        stop(f"the counts do not track the anatomy: VENT raw from V {vent:.3f} (needs {VENT_CHECK})")
    report.update(groups=list(groups), subjects=int(len(subjects)), crops=crops, voxels=voxels,
                  voxels_dilated={c: int(m.sum()) for c, m in wide.items()},
                  counts={c: reads[c] for c in crops}, counts_dilated={c: reads[f"{c}+"] for c in crops},
                  intensity=step_int["regions"], ceiling_191=CEILING_191)
    report["r198"] = summarize(report["counts"], step_int["regions"])
    report["dilated_pairs"] = summarize(report["counts_dilated"], step_int["regions"])["pairs"]
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"R198: {report['r198']['verdict']}", flush=True)
    return report


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 198: stopped: {rep['stopped']}\n"
    else:
        ct, cd, it, groups = rep["counts"], rep["counts_dilated"], rep["intensity"], rep["groups"]
        mx = rep["mixtures"]
        lines = [f"== Stage 198, ADNI: stage 156's anatomical crops read from label-free tissue counts (three-class "
                 f"mixture of each 2 mm T1 scan; posteriors summed per crop); {rep['subjects']} subjects",
                 f"-- checks: subjects rebuilt; stage 156's ANAT step A recomputed within .02; mixtures converged "
                 f"{mx['converged']} of {mx['of']}; VENT raw from V {rep['checks']['vent_raw_V']:.2f} (needs "
                 f"{VENT_CHECK:.2f})",
                 "-- unique parts: counts | dilated counts | T1 intensity | lower-view intensity",
                 f"   {'crop':5s}" + "".join(f"{g:>24s}" for g in groups)]
        for c in rep["crops"]:
            lines.append(f"   {c:5s}" + "".join(
                f"{ct[c]['unique'][g]:+6.2f}|{cd[c]['unique'][g]:+.2f}|{it[c]['T1']['unique'][g]:+.2f}|"
                f"{min(it[c][v]['unique'][g] for v in it[c]):+.2f}" for g in groups))
        lines.append("-- raw measures: counts | T1 intensity")
        for c in rep["crops"]:
            lines.append(f"   {c:5s}" + "".join(
                f"{ct[c]['raw'][g]:+12.2f}|{it[c]['T1']['raw'][g]:+.2f}" for g in groups))
        r = rep["r198"]
        for k, p in r["pairs"].items():
            g = k.split("-")[1]
            d = rep["dilated_pairs"][k]
            lines.append(f"rule R198 {k}: counts {p['counts']:+.2f}, T1 intensity {p['t1']:+.2f} (lower view "
                         f"{p['lower']:+.2f}), gain {p['gain']:+.2f} -> {'improves' if p['improves'] else 'no'}; "
                         f"dilated {d['counts']:+.2f}; two segmenters agree at {rep['ceiling_191'][g]:.2f}")
        lines.append(f"rule R198: {r['verdict']}")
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
