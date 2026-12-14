"""Stage 200 (rules in causal/stage200/NOTES.md, written 13 Dec 20:27 before any code or result): on ADNI, do stage
197's stretch maps read the medial temporal and deep grey own parts through agnostic grid parcels instead of
anatomical crops (R200)? The grids are stage 156's GEO8 and GEO16 (k-means on the coordinates of its domain) and
GEO64 (the same k-means with k = 64). Each parcel's stretch-map voxels give 64 components; stage 156's readout reads
them; each set's read of a group is its best parcel's.

Reused unchanged: stage 156's region_adni (load_work, column_groups, unique_parts, set_crops, step_a, read_crop, pcs,
crop_voxels, geometric, bank_index), stage 179's score179 (subjects_156, compare_step) and stage 197's score197
(same_ids, stretch_features).

    python score200.py OUT.json --work WORK --bank BANK --maps MAPS --crops CROPS_ANAT.npz --cached156 SCORE156.json
        --cached197 SCORE197.json [--exports156 ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score200.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

OWN = (("MT", "MTL"), ("DG", "DGM"))
GAIN = 0.05
GRIDS = {"GEO8": 8, "GEO16": 16, "GEO64": 64}
CACHED = ("GEO8", "GEO16")  # stage 156's grids, its T1 features cached in its work folder
RULE_SET = "GEO64"
NULL_SEED = 200
CEILING_191 = {"MTL": 0.32, "DGM": 0.51}  # stage 191: group-median agreement of two segmenters, region-specific parts


def grid_masks(labels, name):
    return {f"{name}_{i:02d}": labels == i for i in range(GRIDS[name])}


def best(rows, groups):
    """Per kind and group, the parcel that reads it best and its read: {kind: {g: [parcel, read]}}."""
    out = {}
    for kind in ("raw", "unique"):
        out[kind] = {}
        for g in groups:
            c = max(rows, key=lambda p: rows[p][kind][g])
            out[kind][g] = [c, rows[c][kind][g]]
    return out


def overlap(anat_mask, labels, name):
    """The grid parcel holding the most of an anatomical crop's voxels, and the share of the crop it holds."""
    counts = np.bincount(labels[anat_mask & (labels >= 0)], minlength=GRIDS[name])
    i = int(np.argmax(counts))
    return f"{name}_{i:02d}", float(counts[i] / anat_mask.sum())


def summarize(best_stretch, baseline):
    """R200: GEO64's best-parcel stretch read of each own pair's unique part against the anatomical crop's T1
    intensity read."""
    pairs = {}
    for crop, g in OWN:
        parcel, st = best_stretch["unique"][g]
        gain = st - baseline[g]
        pairs[f"{crop}-{g}"] = {"parcel": parcel, "stretch": st, "baseline": baseline[g], "gain": gain,
                                "improves": gain >= GAIN}
    up = [k for k, p in pairs.items() if p["improves"]]
    if len(up) == len(OWN):
        verdict = "agnostic parcels are enough"
    elif up:
        verdict = f"partly ({up[0]})"
    else:
        verdict = "they do not"
    return {"pairs": pairs, "verdict": verdict}


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S
    import score197 as SC

    report = {"stage": 200, "part": "adni"}

    def stop(reason):
        report["stopped"] = reason
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(f"stage 200 stops: {reason}")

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
    if not SC.same_ids(a.bank, a.maps):
        stop("the stretch maps do not hold the bank's subjects in the bank's order")
    unique = R.unique_parts(z, groups, a.jobs)

    parcels = dict(np.load(work / "parcels.npz"))
    domain = parcels["domain"].astype(bool)
    labels = {}
    for name in GRIDS:
        labels[name] = R.geometric(domain, GRIDS[name])
        if name in CACHED and not np.array_equal(labels[name], parcels[name]):
            stop(f"geometric(domain, {GRIDS[name]}) does not reproduce stage 156's {name} parcels")
    print("parcels: GEO8 and GEO16 reproduce stage 156's voxel for voxel; GEO64 made", flush=True)
    masks = {name: grid_masks(labels[name], name) for name in GRIDS}
    sizes = {name: {c: int(m.sum()) for c, m in masks[name].items()} for name in GRIDS}

    cached156 = json.loads(Path(a.cached156).read_text())["sets"]
    t1 = {}
    for name in CACHED:
        crops = R.set_crops(name, feats_cached)
        if crops != list(masks[name]):
            stop(f"stage 156's cached {name} crops are not the parcels: {crops[:3]}")
        step, _ = R.step_a(feats_cached, crops, z, groups, sizes[name], a.jobs, unique)
        misses = S.compare_step(step, cached156[name]["step_a"])
        if misses:
            stop(f"stage 156's {name} step A does not recompute within .02: {misses[:5]}")
        t1[name] = {c: step["regions"][c]["T1"] for c in crops}
    print("intensity: stage 156's GEO8 and GEO16 step A recomputed within .02", flush=True)
    anat_regions = cached156["ANAT"]["step_a"]["regions"]
    baseline = {g: anat_regions[crop]["T1"]["unique"][g] for crop, g in OWN}

    anat = dict(np.load(a.crops))
    anat_crops = [c for c in json.loads(Path(a.cached197).read_text())["crops"]]
    anat_masks = {c: anat[c].astype(bool) for c in anat_crops}
    all_masks = {**anat_masks, **{c: m for name in GRIDS for c, m in masks[name].items()}}
    where = R.bank_index(a.maps)
    feats, finite = SC.stretch_features(R, a.maps, all_masks, subjects, where)
    report["finite"] = finite
    if not all(finite.values()):
        stop(f"a stretch map is not finite inside a crop or parcel: {[c for c, ok in finite.items() if not ok][:5]}")
    print("stretch maps: features for the anatomical crops and every parcel", flush=True)

    vox64, _ = R.crop_voxels(a.bank, masks[RULE_SET])
    where_bank = R.bank_index(a.bank)
    feats64 = {}
    for c in masks[RULE_SET]:
        per = {sp: vox64[(sp, "T1")][c] for sp in ("train", "val", "test")}
        rows = np.stack([per[where_bank[s][0]][where_bank[s][1]] for s in subjects])
        feats64[c] = R.pcs(per["train"], rows)
    del vox64
    print("intensity: GEO64 T1 features", flush=True)

    perm = np.random.default_rng(NULL_SEED).permutation(len(subjects))
    tasks = [("anat", c, feats[c], int(anat_masks[c].sum())) for c in anat_crops]
    tasks += [(name, c, feats[c], sizes[name][c]) for name in GRIDS for c in masks[name]]
    tasks += [("null", c, feats[c][perm], sizes[RULE_SET][c]) for c in masks[RULE_SET]]
    tasks += [("t1", c, feats64[c], sizes[RULE_SET][c]) for c in masks[RULE_SET]]
    rows = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(R.read_crop)(c, kind, f, z, unique, groups, v) for kind, c, f, v in tasks)
    reads = {}
    for c, kind, row in rows:
        reads.setdefault(kind, {})[c] = row
    t1[RULE_SET] = reads["t1"]
    print("stretch maps: every crop and parcel read", flush=True)

    cached197 = json.loads(Path(a.cached197).read_text())
    misses = S.compare_step({"regions": {c: {"STRETCH": reads["anat"][c]} for c in anat_crops}},
                            {"regions": {c: {"STRETCH": cached197["stretch"][c]} for c in anat_crops}})
    if misses:
        stop(f"stage 197's anatomical stretch reads do not recompute within .02: {misses[:5]}")
    print("stretch maps: stage 197's anatomical reads recomputed within .02", flush=True)

    stretch = {name: reads[name] for name in GRIDS}
    report.update(
        groups=list(groups), subjects=int(len(subjects)), sizes=sizes, anat_voxels={c: int(m.sum()) for c, m in
                                                                                   anat_masks.items()},
        stretch=stretch, t1=t1, null=reads["null"], anat_stretch=reads["anat"],
        anat_t1={c: anat_regions[c]["T1"] for c in anat_crops}, baseline=baseline, ceiling_191=CEILING_191,
        best={name: {"stretch": best(stretch[name], groups), "t1": best(t1[name], groups)} for name in GRIDS})
    report["best"]["null"] = best(reads["null"], groups)
    report["overlap"] = {}
    for crop, g in OWN:
        parcel, share = overlap(anat_masks[crop], labels[RULE_SET], RULE_SET)
        report["overlap"][crop] = {"parcel": parcel, "share": share, "group": g,
                                   "stretch": stretch[RULE_SET][parcel]["unique"][g],
                                   "t1": t1[RULE_SET][parcel]["unique"][g]}
    report["kept"] = {}
    for crop, g in OWN:
        whole = reads["anat"][crop]["unique"][g]
        report["kept"][g] = {name: report["best"][name]["stretch"]["unique"][g][1] / whole if whole > 0 else None
                             for name in GRIDS}
    report["r200"] = summarize(report["best"][RULE_SET]["stretch"], baseline)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"R200: {report['r200']['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 200: stopped: {rep['stopped']}\n"
    else:
        groups, b = rep["groups"], rep["best"]
        lines = [f"== Stage 200, ADNI: stage 197's stretch maps read through agnostic grid parcels (k-means on "
                 f"coordinates: GEO8, GEO16, GEO64) instead of anatomical crops; {rep['subjects']} subjects",
                 "-- checks: subjects rebuilt; GEO8 and GEO16 reproduce stage 156's parcels; their step A recomputed "
                 "within .02; stage 197's anatomical stretch reads recomputed within .02; every map finite",
                 "-- parcel sizes (voxels): " + "; ".join(
                     f"{n} {min(s.values())}-{max(s.values())}" for n, s in rep["sizes"].items())
                 + "; anatomical MT " + str(rep["anat_voxels"]["MT"]) + ", DG " + str(rep["anat_voxels"]["DG"])]
        for kind in ("unique", "raw"):
            lines.append(f"-- {kind}, each set's best parcel: stretch maps | T1 intensity")
            lines.append(f"   {'set':12s}" + "".join(f"{g:>14s}" for g in groups))
            for name in rep["sizes"]:
                lines.append(f"   {name:12s}" + "".join(
                    f"{b[name]['stretch'][kind][g][1]:+7.2f}|{b[name]['t1'][kind][g][1]:+.2f}" for g in groups))
            lines.append(f"   {'GEO64 null':12s}" + "".join(f"{b['null'][kind][g][1]:+7.2f}|{'':5s}" for g in groups))
            for crop, g in OWN:
                lines.append(f"   {'ANAT ' + crop:12s}" + "".join(
                    f"{rep['anat_stretch'][crop][kind][h]:+7.2f}|{rep['anat_t1'][crop][kind][h]:+.2f}"
                    for h in groups))
        for crop, o in rep["overlap"].items():
            lines.append(f"-- {o['parcel']} holds the most of {crop} ({o['share']:.0%} of its voxels): {o['group']} "
                         f"unique, stretch {o['stretch']:+.2f}, T1 {o['t1']:+.2f}")
        for g, k in rep["kept"].items():
            lines.append(f"-- share of stage 197's anatomical stretch read of {g} kept by the best parcel: " + ", ".join(
                f"{n} {v:.0%}" if v is not None else f"{n} -" for n, v in k.items()))
        r = rep["r200"]
        for k, p in r["pairs"].items():
            g = k.split("-")[1]
            lines.append(f"rule R200 {k}: GEO64's best parcel ({p['parcel']}) reads {p['stretch']:+.2f} from the "
                         f"stretch maps, the anatomical T1 intensity {p['baseline']:+.2f}, gain {p['gain']:+.2f} -> "
                         f"{'improves' if p['improves'] else 'no'}; selection null's best {b['null']['unique'][g][1]:+.2f}"
                         f"; two segmenters agree at {rep['ceiling_191'][g]:.2f} (stage 191)")
        lines.append(f"rule R200: {r['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.out, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--work", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--maps", required=True)
    p.add_argument("--crops", required=True)
    p.add_argument("--cached156", required=True)
    p.add_argument("--cached197", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
