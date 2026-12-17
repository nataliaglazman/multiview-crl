"""Stage 234's scoring (rules in causal/stage234/NOTES.md, written 16 Dec before any code or result): does a box read
together with the larger parcels that contain it read the MTL and DGM own parts better than the box alone at the same
width, and is any gain only the whole brain's?

Stage 212's 256 boxes are merged on their centres alone (k-means weighted by size) into nested parcels of 64, 16 and 4;
the whole domain is the fifth level. On stage 227's aligned bank and its matched subjects each box is read by stage
227's reader (B: 64 components; the gate) and by three arms of WIDE features: W (the box's first WIDE components), X
(the box's first BOX components and the whole domain's first WHOLE) and P (the box's first BOX components and the first
ANCESTOR of each of its four ancestors). In every arm the box is chosen per outer fold on the training folds alone
(score212.chosen). R234a: P - W; R234b, where R234a adds: P - X and X - W; T1 own parts of MTL and DGM; margin MARGIN
from noise234.py. Described: every read for T1 and FLAIR, raw and own; each arm against B; each level's best single
parcel; the pyramid's sizes and connected pieces.

Reused unchanged: stage 223's score223 (masked_voxels), and through it stages 156 (region_adni, crop_gate), 179
(subjects_156), 212 (fast_reads, chosen, read_of, folds_of, parcel_names) and 213 (the groups and kinds).

    python score234.py OUT.json --old-bank OLD --new-bank NEW --cached227 SCORE227.json --work WORK
        --parcels PARCELS212.NPZ [--exports156 ... --ae96 ... --ae96-untrained ... --floors ... --stage150 ...
        --manifest ... --anchors ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score234.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import score213 as S3
import score223 as SC

STAGE = 234
SEED = 234  # the pyramid's k-means and the resamples
RESAMPLES = 1000
MARGIN = 0.0302  # noise234.py (16 Dec 13:06, before any result): .03017, rounded up; NOTES.md
B_TOL = 0.002  # B against stage 227's family reads
LEVELS = (64, 16, 4)  # the merged levels; the whole domain is the fifth
KMEANS_STARTS = 10
COMPONENTS = 64  # B (stage 227's reader) and each level's single-parcel read
BOX = 64  # the box's part of X and P
WHOLE = 64  # the whole domain's part of X
ANCESTOR = 16  # each ancestor's part of P
WIDE = 128  # every arm's width: W's components; BOX + WHOLE; BOX + 4 * ANCESTOR
ARMS = ("W", "X", "P")
COMPARISONS = (("P", "W"), ("P", "X"), ("X", "W"))
SOURCES = (("T1", "t1"), ("FLAIR", "flair"))


def pcs(train, rows, k):
    """region_adni.pcs with k components (its own math: the Gram eigendecomposition of the centred training rows)."""
    xt = np.asarray(train, np.float32)
    mean = xt.mean(0)
    xt = xt - mean
    vals, vecs = np.linalg.eigh((xt @ xt.T).astype(np.float64))
    order = np.argsort(vals)[::-1][:k]
    basis = (xt.T @ vecs[:, order]) / np.sqrt(np.maximum(vals[order], 1e-12))
    return ((np.asarray(rows, np.float32) - mean) @ basis).astype(np.float64)


def pyramid(labels, domain, levels=LEVELS, seed=SEED, starts=KMEANS_STARTS):
    """The boxes merged on coordinates alone: k-means (`starts` starts, `seed`, weighted by size) on the box centres
    into levels[0] parcels, then on those parcels' centres into levels[1], and so on. Returns (the box values in
    order, {k: each box's parcel at level k}), parcels numbered in the order of their first box. A parcel is the union
    of its boxes, so the levels nest exactly. ValueError if a level has an empty parcel."""
    from sklearn.cluster import KMeans

    lab = labels[domain]
    values = np.unique(lab[lab >= 0])
    xyz = np.argwhere(domain).astype(np.float64)
    box_size = np.array([(lab == v).sum() for v in values], np.float64)
    box_centre = np.stack([xyz[lab == v].mean(0) for v in values])
    unit, centres, sizes = np.arange(len(values)), box_centre, box_size
    out = {}
    for k in levels:
        assign = KMeans(k, n_init=starts, random_state=seed).fit_predict(centres, sample_weight=sizes)
        box = assign[unit]
        uniq, first = np.unique(box, return_index=True)
        if len(uniq) != k:
            raise ValueError(f"k-means left {k - len(uniq)} of the {k} parcels empty")
        relabel = np.empty(k, np.int64)
        relabel[np.argsort(first)] = np.arange(k)
        out[k] = relabel[np.searchsorted(uniq, box)]
        unit = out[k]
        sizes = np.bincount(unit, weights=box_size, minlength=k)
        centres = np.stack([np.bincount(unit, weights=box_size * box_centre[:, d], minlength=k) for d in range(3)], 1)
        centres /= sizes[:, None]
    return values, out


def describe(levels, box_of, domain):
    """Per level: boxes and voxels per parcel (min, median, max) and how many connected pieces (26-neighbours) each
    parcel has."""
    from scipy import ndimage

    sizes = np.bincount(box_of)
    out = {}
    for k, parcel in levels.items():
        boxes = np.bincount(parcel, minlength=k)
        voxels = np.bincount(parcel, weights=sizes, minlength=k)
        pieces = []
        of_voxel = parcel[box_of]
        for p in range(k):
            mask = np.zeros(domain.shape, bool)
            mask[domain] = of_voxel == p
            pieces.append(int(ndimage.label(mask, structure=np.ones((3, 3, 3)))[1]))
        out[f"L{k}"] = {"parcels": int(k), "boxes": [int(boxes.min()), float(np.median(boxes)), int(boxes.max())],
                        "voxels": [int(voxels.min()), float(np.median(voxels)), int(voxels.max())],
                        "pieces_max": int(max(pieces)), "parcels_in_more_than_one_piece": int(sum(x > 1 for x in pieces))}
    return out


def read_box(name, train, rows, targets, whole, ancestors, k):
    """One box: B (k["B"] components), W (k["W"]), X (k["box"] and the whole domain's part) and P (k["box"] and each
    ancestor's part). The widths come as an argument because loky's workers import this module afresh. Returns each
    arm's out-of-fold predictions and inner scores, and the arms' widths."""
    import score212 as SC2

    f = pcs(train, rows, max(k["W"], k["B"], k["box"]))
    out = {"name": name, "finite": bool(np.isfinite(f).all())}
    if not out["finite"]:
        return out
    sets = {"B": f[:, :k["B"]], "W": f[:, :k["W"]], "X": np.hstack([f[:, :k["box"]], whole]),
            "P": np.hstack([f[:, :k["box"]]] + list(ancestors))}
    out["widths"] = {arm: int(x.shape[1]) for arm, x in sets.items()}
    for arm, x in sets.items():
        _, out[arm], out[f"{arm}_inner"] = SC2.fast_reads(x, targets)
    return out


def read_feats(name, feats, targets):
    import score212 as SC2

    out = {"name": name, "finite": bool(np.isfinite(feats).all())}
    if out["finite"]:
        _, out["pred"], out["inner"] = SC2.fast_reads(feats, targets)
    return out


def call(d, m):
    lo, hi = d["interval"]
    return "gains" if d["gain"] >= m and lo > 0 else "loses" if d["gain"] <= -m and hi < 0 else "neither"


def verdicts(comp, m):
    """R234a and R234b from the T1 own-part comparisons {"P-W": {group: d}, ...} (NOTES.md, with amendment A1)."""
    out = {}
    for g in S3.RULE_GROUPS:
        calls = {f"{a}-{b}": call(comp[f"{a}-{b}"][g], m) for a, b in COMPARISONS}
        a = {"gains": "adds", "loses": "costs"}.get(calls["P-W"], "no different")
        if a != "adds":
            b = "not read"
        elif calls["P-X"] == "gains":
            b = "the middle scales add"
        elif calls["X-W"] == "gains":
            b = "the whole brain carries it"
        else:
            b = "unresolved"
        out[g] = {"R234a": a, "R234b": b, "calls": calls,
                  "gain_of_m_excluded (described)": bool(comp["P-W"][g]["interval"][1] < m)}
    text = "; ".join(f"{g}: R234a {v['R234a']}" + (f", R234b {v['R234b']}" if v["R234a"] == "adds" else "")
                     for g, v in out.items())
    return {"rules": out, "margin": m, "verdict": text}


def score(out, a):
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R
    import score179 as S
    import score212 as SC2

    report = {"stage": STAGE, "part": "adni", "margin": MARGIN,
              "widths": {"B": COMPONENTS, "box": BOX, "whole": WHOLE, "ancestor": ANCESTOR, "arms": WIDE}}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    if MARGIN is None:
        stop("the margin has not been set from noise234.py")
    if BOX + WHOLE != WIDE or BOX + (len(LEVELS) + 1) * ANCESTOR != WIDE:
        stop("the arms' widths are not matched")

    def ids_of(bank):
        return {sp: np.load(Path(bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SC.SPLITS}

    old_ids, new_ids = ids_of(a.old_bank), ids_of(a.new_bank)
    dropped = set(np.concatenate(list(old_ids.values()))) - set(np.concatenate(list(new_ids.values())))
    for sp in SC.SPLITS:
        if list(new_ids[sp]) != [s for s in old_ids[sp] if s not in dropped]:
            stop(f"the new bank's {sp} ids are not the old bank's minus the dropped, in order")
    a.bank = a.old_bank
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects, z_re = np.array(list(R.bank_index(a.old_bank))), z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    unique = R.unique_parts(z, groups, a.jobs)
    targets, cols = [], {}
    for kind, src in (("raw", z), ("unique", unique)):
        for g in S3.READ_GROUPS:
            ms = list(range(len(targets), len(targets) + len(groups[g])))
            targets += [src[:, j] for j in groups[g]]
            cols[(kind, g)] = (ms, src[:, groups[g]].var(0))
    targets = np.column_stack(targets)
    keep = np.array([s not in dropped for s in subjects])
    subj, tgt = subjects[keep], targets[keep]
    n = len(subj)
    t = np.column_stack([G.standardized(tgt[:, j].reshape(-1, 1))[:, 0] for j in range(tgt.shape[1])])
    folds = SC2.folds_of(n)
    report["subjects"] = int(n)

    parcels = np.load(a.parcels)
    domain = parcels["domain"].astype(bool)
    labels = parcels[S3.SET]
    if not np.array_equal(R.geometric(domain, 256), labels):
        stop("geometric(domain, 256) does not reproduce stage 212's GEO256 boxes")
    try:
        values, levels = pyramid(labels, domain)
    except ValueError as e:
        stop(f"the pyramid: {e}")
    box_of = np.searchsorted(values, labels[domain])
    box_names = {c: int(np.searchsorted(values, v)) for c, v in SC2.parcel_names(S3.SET, labels).items()}
    box_cols = [np.flatnonzero(box_of == i) for i in range(len(values))]
    parcel_cols = {k: [np.flatnonzero(levels[k][box_of] == p) for p in range(k)] for k in LEVELS}
    report["pyramid"] = {"boxes": len(values), "levels": describe(levels, box_of, domain),
                         "domain_voxels": int(domain.sum())}
    save()
    print(f"the pyramid: {len(values)} boxes into " + ", ".join(map(str, LEVELS)) + ", 1", flush=True)
    where = R.bank_index(a.new_bank)

    reads, level_reads, widths = {}, {}, {}
    for source, key in SOURCES:
        dom = SC.masked_voxels(a.new_bank, domain, key)
        rows = np.stack([dom[where[s][0]][where[s][1]] for s in subj])
        train = dom["train"]
        del dom
        whole = pcs(train, rows, max(WHOLE, ANCESTOR, COMPONENTS))
        lv = {k: [pcs(train[:, c], rows[:, c], max(COMPONENTS, ANCESTOR)) for c in parcel_cols[k]] for k in LEVELS}
        if not (np.isfinite(whole).all() and all(np.isfinite(x).all() for v in lv.values() for x in v)):
            stop(f"a parcel's {source} components are not finite")
        res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(read_box)(c, train[:, box_cols[i]], rows[:, box_cols[i]], tgt, whole[:, :WHOLE],
                              [lv[k][levels[k][i]][:, :ANCESTOR] for k in LEVELS] + [whole[:, :ANCESTOR]],
                              {"B": COMPONENTS, "W": WIDE, "box": BOX})
            for c, i in box_names.items())
        if not all(r["finite"] for r in res):
            stop(f"a box's {source} components are not finite")
        widths[source] = sorted({tuple(sorted(r["widths"].items())) for r in res})
        if any(dict(w)[arm] != WIDE for w in widths[source] for arm in ARMS) or \
                any(dict(w)["B"] != COMPONENTS for w in widths[source]):
            stop(f"an arm's {source} width is not as the rules set it: {widths[source]}")
        for arm in ("B",) + ARMS:
            reads[(source, arm)] = ({r["name"]: r[arm] for r in res}, {r["name"]: r[f"{arm}_inner"] for r in res})
        del res
        jobs = [(f"L{k}_{p:02d}", lv[k][p][:, :COMPONENTS]) for k in LEVELS for p in range(k)]
        jobs.append(("L1_00", whole[:, :COMPONENTS]))
        res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(read_feats)(c, x, tgt) for c, x in jobs)
        if not all(r["finite"] for r in res):
            stop(f"a level's {source} components are not finite")
        for r in res:
            level_reads.setdefault((source, r["name"].split("_")[0]), ({}, {}))
            level_reads[(source, r["name"].split("_")[0])][0][r["name"]] = r["pred"]
            level_reads[(source, r["name"].split("_")[0])][1][r["name"]] = r["inner"]
        del res, train, rows, whole, lv
        print(f"{source}: every box and parcel read", flush=True)
    report["arm_widths"] = {s: [dict(w) for w in v] for s, v in widths.items()}

    fam, fam_preds = {}, {}

    def family(source, tag, pool):
        preds, inners = pool[(source, tag)]
        names = list(preds)
        fam.setdefault(source, {})[tag] = {}
        for k in S3.KINDS:
            fam[source][tag][k] = {}
            for g in S3.READ_GROUPS:
                ms, w = cols[(k, g)]
                p, picks = SC2.chosen(names, preds, inners, folds, ms, w)
                fam_preds[(source, tag, k, g)] = p
                fam[source][tag][k][g] = {"read": SC2.read_of(t, p, ms, w), "picks": picks}

    for source, _ in SOURCES:
        for tag in ("B",) + ARMS:
            family(source, tag, reads)
        for tag in [f"L{k}" for k in LEVELS] + ["L1"]:
            family(source, tag, level_reads)

    cached = json.loads(Path(a.cached227).read_text())
    if "families" not in cached or cached.get("subjects") != n:
        stop("stage 227's score.json holds no family reads for these subjects")
    worst = max(((s, k, g, abs(fam[s]["B"][k][g]["read"] - cached["families"][s][k][g]["read"]))
                 for s, _ in SOURCES for k in S3.KINDS for g in S3.READ_GROUPS), key=lambda x: x[3])
    report["B_check"] = {"max_diff": worst[3], "worst": f"{worst[0]} {worst[1]} {worst[2]}"}
    if worst[3] > B_TOL:
        report["families"] = fam
        stop(f"B does not reproduce stage 227's reads (largest difference {worst[3]:.4f}, {report['B_check']['worst']})")
    print(f"B reproduces stage 227 within {worst[3]:.1e}", flush=True)
    report["families"] = {s: {tag: v for tag, v in fam[s].items() if not tag.startswith("L")} for s in fam}
    report["levels (described)"] = {s: {tag: v for tag, v in fam[s].items() if tag.startswith("L")} for s in fam}
    save()

    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, n, n) for _ in range(RESAMPLES)]

    def rd(source, tag, kind, g, i=None):
        ms, w = cols[(kind, g)]
        return SC2.read_of(t, fam_preds[(source, tag, kind, g)], ms, w, i)

    pairs = [f"{x}-{y}" for x, y in COMPARISONS] + [f"{arm}-B" for arm in ARMS]
    comparisons = {}
    for source, _ in SOURCES:
        for kind in S3.KINDS:
            for pair in pairs:
                x, y = pair.split("-")
                for g in S3.READ_GROUPS:
                    draws = [rd(source, x, kind, g, i) - rd(source, y, kind, g, i) for i in idx]
                    comparisons.setdefault(source, {}).setdefault(kind, {}).setdefault(pair, {})[g] = {
                        "gain": rd(source, x, kind, g) - rd(source, y, kind, g),
                        "interval": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
    report["comparisons"] = comparisons
    report["rules"] = verdicts(comparisons["T1"]["unique"], MARGIN)
    if "_S_" in json.dumps(report):
        stop("an ID-like string in the report")
    save()
    print(f"stage {STAGE}: {report['rules']['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage {STAGE}: stopped: {rep['stopped']}\n"
    else:
        fam, lvl, comp = rep["families"], rep["levels (described)"], rep["comparisons"]
        fmt = lambda d: f"{d['gain']:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}]"  # noqa: E731
        sources = [s for s, _ in SOURCES]
        lines = [f"== Stage {STAGE}, ADNI: a box with the larger parcels that contain it; {rep['subjects']} subjects; "
                 f"margin {rep['margin']:.3f}; B reproduces stage 227 within {rep['B_check']['max_diff']:.1e}",
                 "-- the pyramid: " + "; ".join(
                     f"{k}: boxes {v['boxes'][0]}/{v['boxes'][1]:g}/{v['boxes'][2]}, voxels {v['voxels'][0]}/"
                     f"{v['voxels'][1]:g}/{v['voxels'][2]}, parcels in more than one piece "
                     f"{v['parcels_in_more_than_one_piece']}" for k, v in rep["pyramid"]["levels"].items())]
        for kind in ("unique", "raw"):
            lines.append(f"-- {kind} reads by arm (T1 / FLAIR): " + "; ".join(
                f"{tag} " + " ".join(f"{g} {fam['T1'][tag][kind][g]['read']:.3f}/{fam['FLAIR'][tag][kind][g]['read']:.3f}"
                                     for g in S3.READ_GROUPS) for tag in ("B",) + ARMS))
            lines.append(f"-- {kind} reads, each level's best parcel (T1 / FLAIR): " + "; ".join(
                f"{tag} " + " ".join(f"{g} {lvl['T1'][tag][kind][g]['read']:.3f}/{lvl['FLAIR'][tag][kind][g]['read']:.3f}"
                                     for g in S3.READ_GROUPS) for tag in lvl["T1"]))
            for s in sources:
                lines.append(f"-- {s} {kind} comparisons{' (the rules: MTL, DGM)' if (s, kind) == ('T1', 'unique') else ''}: "
                             + "; ".join(f"{pair} " + ", ".join(f"{g} {fmt(v[g])}" for g in S3.READ_GROUPS)
                                         for pair, v in comp[s][kind].items()))
        for g, v in rep["rules"]["rules"].items():
            lines.append(f"-- {g}: calls " + ", ".join(f"{p} {c}" for p, c in v["calls"].items())
                         + f"; a gain of m excluded: {v['gain_of_m_excluded (described)']}")
        lines.append("rules: " + rep["rules"]["verdict"])
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("path")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        return rules(a.path, a.summary)
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--old-bank", required=True)
    p.add_argument("--new-bank", required=True)
    p.add_argument("--cached227", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--parcels", required=True)
    for opt in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{opt}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
