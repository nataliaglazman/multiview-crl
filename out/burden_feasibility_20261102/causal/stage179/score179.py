"""Stage 179's ADNI reading, on the cluster (rules in causal/stage179/NOTES.md): rule A179 (stage 166's A166,
unchanged) and the described measures. Only aggregates leave the cluster (score.json, checked for subject IDs by the
job). Labels only score.

Stage 156's region_adni.py and its pinned modules are reused unchanged (on the path from stage156/):
  - the subjects are stage 156's (its prepare()'s selection, as subjects_156 here), checked by rebuilding stage 156's
    cached targets z exactly (atol 1e-9) before anything is read;
  - the readout is step A's read_crop: each FreeSurfer group's kernel R2 of its unique part (raw described), per view;
  - the baseline is stage 156's GEO16 step A on the parcels' 64 components, recomputed from the cached inputs and
    checked against the cached GEO16.json (every crop, view and group, unique and raw, within .02) before any block is
    read.
Blocks: stage 179's exports (every bank subject per split; 16 parcels x 8 units per view), rows taken for stage 156's
subjects through the bank's ids; parcel g{i:02d} is stage 156's GEO16_{i:02d} (both are the int map's label order).

A179: entries are the (parcel, group) pairs where the block (lower view, median over the three seeds) or the
components (lower view) read the group's unique part at >= .10; gain = block - components. Median gain >= .05 with at
least 2/3 of the entries gaining: the trained parcels read their regions better than their fixed-voxel components;
median <= -.05: worse; otherwise no different.

    python score179.py OUT_JSON --work W --exports E --bank B [stage 156's other inputs, as job_s156.sh passes them]
                       [--seeds 42 1 2] [--jobs 16] [--no-map]
    python score179.py rules OUT_JSON [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (42, 1, 2)
KINDS = ("trained", "at20000", "untrained")
UNITS, PARCELS = 8, 16
ENTRY, BETTER, SHARE = 0.10, 0.05, 2 / 3
VIEW_KEYS = {"T1": "t1", "FLAIR": "flair"}


def subjects_156(a):
    """Stage 156's prepare(), its subject selection and targets only, line for line: (subjects, z, acq)."""
    import adni_anchors as A
    import adni_audit as AU
    import crop_gate as G
    import name_content as N
    import region_adni as R
    import shared_measures as SM

    codes = {f"C20_s{s}": f"{a.exports156}/{R.EXPORT.format(s)}.npz" for s in R.SEEDS}
    codes.update({"AE96": a.ae96, "AE96_UNTRAINED": a.ae96_untrained})
    floors = {f"FLOOR_s{s}": Path(a.floors) / f"{R.EXPORT.format(s)}.npz" for s in R.SEEDS}
    codes.update({k: str(p) for k, p in floors.items() if p.exists()})
    for fam, pattern in R.WIDER.items():
        for s in R.SEEDS:
            p = Path(a.stage150) / f"{pattern.format(s)}.npz"
            if p.exists():
                codes[f"{fam}_s{s}"] = str(p)
    reps, (ids_tr, ids_he) = A.representations(codes, {}, [], a.bank)
    all_ids = np.concatenate([ids_tr, ids_he]).astype(str)
    values, near, identity = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, _, raw_counts = SM.raw_measures(a.anchors, a.freesurfer)
    names = json.loads((Path(R.HERE) / "measure_names.json").read_text())
    lobes = R.lobe_codes(names)
    info, _ = AU.subjects(a.manifest, a.anchors)
    present = [s for s in all_ids if s in info]
    lab = AU.label_codes(info, present)
    acq_of = dict(zip(present, np.concatenate([AU.one_hot(*lab[k]) for k in N.ACQUISITION], 1)))
    rows = {}
    for s in all_ids:
        if s in near and s in raw and s in acq_of:
            r = R.measure_row(raw[s][0], raw[s][1], lobes)
            if np.isfinite(r).all():
                rows[s] = r
    keep = np.array([i for i, s in enumerate(all_ids) if s in rows])
    subjects = all_ids[keep]
    z_raw = np.array([rows[s] for s in subjects], np.float64)
    acq = np.array([acq_of[s] for s in subjects])
    return subjects, G.standardized(R.residualized(z_raw, acq)), acq


def rows_for(path, subjects, where):
    """An export's blocks for ``subjects`` in order: {view: (n, 128)}."""
    d = np.load(path, allow_pickle=True)
    out = {}
    for v, key in VIEW_KEYS.items():
        per = {sp: d[f"{sp}_{key}"] for sp in ("train", "val", "test")}
        out[v] = np.stack([per[where[s][0]][where[s][1]] for s in subjects]).astype(np.float64)
    return out


def block(codes, k):
    return {v: codes[v][:, k * UNITS:(k + 1) * UNITS] for v in codes}


def acq_read(x, acq):
    """Acquisition read from x: the variance-weighted kernel R2 of the one-hot columns (described)."""
    import crop_gate as G

    cols = [j for j in range(acq.shape[1]) if acq[:, j].var() > 0]
    r2 = [G.kernel_r2(x, acq[:, j]) for j in cols]
    w = acq[:, cols].var(0)
    return float(np.sum(np.array(r2) * w) / w.sum())


def compare_step(new, old, tol=0.02):
    """Every crop, view, group and kind (raw, unique) within tol: the list of misses."""
    misses = []
    for c, views in old["regions"].items():
        for v, row in views.items():
            for kind in ("raw", "unique"):
                for g, x in row[kind].items():
                    y = new["regions"][c][v][kind][g]
                    if abs(x - y) > tol:
                        misses.append(f"{c} {v} {kind} {g}: {x:.3f} cached, {y:.3f} now")
    return misses


def lower(row, kind, g):
    return min(row[v][kind][g] for v in row)


def verdict_a179(gains):
    if not gains:
        return "not read (no entries)"
    med = float(np.median(gains))
    share = sum(x > 0 for x in gains) / len(gains)
    if med >= BETTER and share >= SHARE:
        return "the trained parcels read their regions better than their fixed-voxel components"
    if med <= -BETTER:
        return "worse"
    return "no different"


def summarize(rep):
    groups = rep["groups"]
    comp = rep["components"]
    entries = []
    for k in range(PARCELS):
        c, cc = f"g{k:02d}", f"GEO16_{k:02d}"
        for g in groups:
            b = float(np.median([lower(rep["blocks"][str(s)]["trained"][c], "unique", g) for s in rep["seeds"]]))
            x = lower(comp[cc], "unique", g)
            if b >= ENTRY or x >= ENTRY:
                entries.append({"parcel": c, "group": g, "block": b, "components": x, "gain": b - x})
    gains = [e["gain"] for e in entries]
    return {"entries": entries, "median_gain": float(np.median(gains)) if gains else None,
            "gaining": sum(x > 0 for x in gains), "verdict": verdict_a179(gains)}


def score(out, a):
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R

    work = Path(a.work)
    z, codes156, feats, _ = R.load_work(work)
    facts = json.loads((work / "facts.json").read_text())
    cached = json.loads((work / "GEO16.json").read_text())["step_a"]
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        where = R.bank_index(a.bank)
        subjects = np.array(list(where))
        z_re = z
    else:
        subjects, z_re, _ = subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        raise SystemExit(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    acq = np.load(work / "inputs.npz")["acq"]
    print(f"subjects: {len(subjects)}, stage 156's targets rebuilt exactly", flush=True)
    unique = R.unique_parts(z, groups, a.jobs)
    crops = R.set_crops("GEO16", feats)
    voxels = facts["crops"]["GEO16"]
    step, _ = R.step_a(feats, crops, z, groups, voxels, a.jobs, unique)
    misses = compare_step(step, cached)
    if misses:
        raise SystemExit(f"stage 156's GEO16 step A does not recompute within .02: {misses[:5]}")
    print("stage 156's GEO16 step A recomputed within .02", flush=True)
    where = R.bank_index(a.bank)
    rep = {"stage": "179", "part": "adni", "seeds": list(a.seeds), "groups": list(groups),
           "subjects": int(len(subjects)), "components": step["regions"], "blocks": {}, "acquisition": {},
           "whole": {}, "C20": {}}
    jobs = []
    loaded = {}
    for s in a.seeds:
        for kind in KINDS:
            path = Path(a.exports) / f"s{s}_{kind}.npz"
            if not path.exists():
                raise SystemExit(f"missing export {path}")
            loaded[(s, kind)] = rows_for(path, subjects, where)
            for k in range(PARCELS):
                b = block(loaded[(s, kind)], k)
                jobs += [((s, kind, f"g{k:02d}", v), b[v]) for v in b]
            if kind == "trained":
                jobs += [((s, kind, "whole", v), loaded[(s, kind)][v]) for v in VIEW_KEYS]
    for s in a.seeds:
        if f"C20_s{s}" in codes156:
            jobs += [((s, "C20", "C20", v), codes156[f"C20_s{s}"][i]) for i, v in enumerate(VIEW_KEYS)]
    rows = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(R.read_crop)(key, key[3], x, z, unique, groups, 0) for key, x in jobs)
    for key, _, row in rows:
        s, kind, c, v = key
        if c == "whole":
            rep["whole"].setdefault(str(s), {})[v] = {k: row[k] for k in ("raw", "unique")}
        elif c == "C20":
            rep["C20"].setdefault(str(s), {})[v] = {k: row[k] for k in ("raw", "unique")}
        else:
            rep["blocks"].setdefault(str(s), {}).setdefault(kind, {}).setdefault(c, {})[v] = \
                {k: row[k] for k in ("raw", "unique")}
    acq_jobs = [((s, f"g{k:02d}", v), block(loaded[(s, "trained")], k)[v]) for s in a.seeds for k in range(PARCELS)
                for v in VIEW_KEYS]
    acq_rows = Parallel(n_jobs=a.jobs, backend="loky")(delayed(acq_read)(x, acq) for _, x in acq_jobs)
    for (key, _), r in zip(acq_jobs, acq_rows):
        s, c, v = key
        rep["acquisition"].setdefault(str(s), {}).setdefault(c, {})[v] = r
    rep["components_acquisition"] = {}
    comp_acq = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(acq_read)(feats[f"{c}_{v}"], acq) for c in crops for v in VIEW_KEYS)
    for (c, v), r in zip([(c, v) for c in crops for v in VIEW_KEYS], comp_acq):
        rep["components_acquisition"].setdefault(c, {})[v] = r
    try:
        import intrinsic_dimension

        rep["width"] = {str(s): {f"g{k:02d}": {v: float(intrinsic_dimension.two_nn(G.standardized(x)))
                                               for v, x in block(loaded[(s, "trained")], k).items()}
                                 for k in range(PARCELS)} for s in a.seeds}
    except ImportError:
        rep["width"] = "not available on the cluster's path"
    rep["a179"] = summarize(rep)
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    if a.map:
        sys.path.insert(0, str(HERE))
        import block_map as B

        rep["map"] = {}
        for s in a.seeds:
            blocks = {f"g{k:02d}": block(loaded[(s, "trained")], k) for k in range(PARCELS)}
            res = B.analyse(blocks, a.jobs)
            own, pairs = B.found(res)
            rep["map"][str(s)] = {"own": own, "pairs": pairs, "flagged": res["flagged"], "c": res["c"],
                                  "own_counts": res["own"], "pair_counts": res["pairs"]}
            print(f"stage 178's map, seed {s}: own {own}; pairs {pairs}", flush=True)
            Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    sm = summarize(rep)
    lines = [f"stage 179, ADNI 2 mm: {rep['subjects']} subjects (stage 156's), GEO16 blocks (dense readout, per-parcel "
             f"batches, 40,000 steps), seeds {', '.join(map(str, rep['seeds']))}; groups {', '.join(rep['groups'])}"]
    lines.append("-- entries (block = lower view, median over seeds; unique parts): parcel group | block | components "
                 "| gain")
    for e in sm["entries"]:
        lines.append(f"  {e['parcel']} {e['group']:6s} | {e['block']:.2f} | {e['components']:.2f} | {e['gain']:+.2f}")
    lines.append(f"rule A179: {len(sm['entries'])} entries; median gain "
                 f"{sm['median_gain']:+.3f}; {sm['gaining']} of {len(sm['entries'])} gaining: {sm['verdict']}"
                 if sm["entries"] else "rule A179: no entries")
    lines.append("-- described")
    for kind in ("at20000", "untrained"):
        meds = []
        for e in sm["entries"]:
            meds.append(float(np.median([lower(rep["blocks"][str(s)][kind][e["parcel"]], "unique", e["group"])
                                         for s in rep["seeds"]])))
        lines.append(f"  {kind}: the entries' block reads, median {np.median(meds):.2f} (trained "
                     f"{np.median([e['block'] for e in sm['entries']]):.2f})" if meds else f"  {kind}: no entries")
    for s in rep["seeds"]:
        w = rep["whole"].get(str(s))
        c20 = rep["C20"].get(str(s))
        if w:
            txt = "; ".join(f"{g} {lower(w, 'unique', g):.2f}" + (f"/{lower(c20, 'unique', g):.2f}" if c20 else "")
                            for g in rep["groups"])
            lines.append(f"  s{s}: the whole 128-unit parcel code / C20, unique parts (lower view): {txt}")
    acq = [min(rep["acquisition"][str(s)][c].values()) for s in rep["seeds"] for c in rep["acquisition"][str(s)]]
    cacq = [min(v.values()) for v in rep["components_acquisition"].values()]
    lines.append(f"  acquisition read from each block (lower view): median {np.median(acq):.2f}, max {max(acq):.2f}; "
                 f"from the components: median {np.median(cacq):.2f}")
    if "map" in rep:
        for s, m in rep["map"].items():
            lines.append(f"  stage 178's map, s{s}: blocks with own content {m['own']}; exclusive pairs {m['pairs']}; "
                         f"flagged {m['flagged']}")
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
    p.add_argument("--exports", required=True)
    p.add_argument("--bank", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--no-map", dest="map", action="store_false")
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    sys.exit(main())
