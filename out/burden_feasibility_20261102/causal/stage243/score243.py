"""Stage 243 (rules in causal/stage243/NOTES.md, written 16 Dec 21:23 before any code or result): do stage 212's 256
boxes show more of the MTL and DGM own parts at 1 mm than at 2 mm, T1 and FLAIR read apart?

Per box and scan, the bank's training subjects' top 64 principal components (stage 156's pcs) at 2 mm (adni/bank_n4_96)
and at 1 mm (adni/bank_n4_192; each 2 mm voxel's eight 1 mm voxels on the 1 mm bank's grid, stage 190's amendment A1),
applied to stage 156's 1,019 subjects and read by stage 235's corrected readout (honest targets; in each outer fold the
box with the best training-fold score).
R243a (FLAIR) and R243b (T1), per group (MTL, DGM): d = the 1 mm read minus the 2 mm read of the same scan, with its
    paired 95% interval (1,000 subject resamples): "more" when d >= .035 with the interval above zero, "less" when
    d <= -.035 with the interval below zero, otherwise "no different". The calls at .02 are described.
Gates (each stops the job with no verdict):
    G1  the 2 mm reads reproduce stage 235's published pass A reads of the boxes' T1 and FLAIR components (corrected and
        original designs; VENT, MTL, DGM), each within .002;
    G2  stage 156's subjects and targets rebuild exactly, and the two banks hold the same subjects in the same order;
    G3  stage 190's alignment check on A1's grid (8 training subjects per scan: r >= .99, and better than any one-voxel
        shift);
    G4  every 1 mm box holds exactly 8 times its 2 mm voxels, and no domain voxel wraps around the 1 mm box.
Described: VENT; the original readout; the calls at .02; the boxes chosen; the voxel counts; the alignment numbers; the
three anchor boxes (214, 121, 028) read alone at 64 and at 256 components, both sizes and scans.

Reused unchanged: stage 235's score235 (Layout, read_both, family, compare) and core235, stage 223's masked_voxels,
stage 212's parcel_names, stage 190's upsample, grid_offsets, alignment, aligned and same_subjects, stage 179's
subjects_156 and stage 156's region_adni.

    python score243.py OUT.json --bank BANK96 --bank1 BANK192 --work WORK --parcels PARCELS212.NPZ --cached235 S235.json
        [--exports156 ... --ae96 ... --ae96-untrained ... --floors ... --stage150 ... --manifest ... --anchors ...
        --freesurfer ...] [--anchor-boxes A,B,C] [--jobs 30] [--subjects-from-bank]
    python score243.py rules OUT.json [--summary TXT]

Everything written to OUT.json is an aggregate over subjects.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import core235 as K

STAGE = 243
GROUPS = ("VENT", "MTL", "DGM")
RULE_GROUPS = ("MTL", "DGM")
DESIGNS = ("original", "corrected")
VIEWS = {"T1": "t1", "FLAIR": "flair"}
SIZES = ("2mm", "1mm")
RULES = {"R243a": "FLAIR", "R243b": "T1"}
MARGIN, DESCRIBED_MARGIN = 0.035, 0.02
READ_TOL = 0.002
SEED = 243  # the paired resamples
SET = "GEO256"
ANCHORS = ("GEO256_214", "GEO256_121", "GEO256_028")
WIDE = 256
BATCH = 60  # boxes per batch: two full passes of 30 workers; about 5 GB at 1 mm
WORDS = {"above": "more", "below": "less", "level": "no different"}


def call(gain, interval, margin=MARGIN):
    return WORDS[K.call(gain, interval, margin)]


def verdicts(comp, margin=MARGIN):
    """{rule: {group: call}} from one design's comparisons {view: {group: compare(...)}}."""
    return {rule: {g: call(comp[view][g]["gain"], comp[view][g]["interval"], margin) for g in RULE_GROUPS}
            for rule, view in RULES.items()}


def follows(v):
    more = [f"{rule} {g}" for rule in RULES for g in RULE_GROUPS if v[rule][g] == "more"]
    if more:
        return f"a 1 mm box model is worth proposing ({', '.join(more)}: more); the user decides"
    return "this check gives no reason to build a 1 mm box model"


def to_1mm(arr, offsets, outside):
    """Each 2 mm voxel split into its eight 1 mm voxels on the 1 mm bank's grid (stage 190's to_1mm, for any map);
    ValueError if a voxel that is not `outside` would wrap around the box."""
    import score190 as S90

    up = S90.upsample(arr)
    for ax, o in enumerate(offsets):
        if o:
            n = up.shape[ax]
            edge = up.take(range(0, -o) if o < 0 else range(n - o, n), axis=ax)
            if (edge != outside).any():
                raise ValueError("a domain voxel would wrap around the 1 mm box")
            up = np.roll(up, o, axis=ax)
    return up


def wide_pcs(train, rows, k=WIDE):
    """Stage 156's pcs with k components instead of 64 (the described anchor reads)."""
    xt = np.asarray(train, np.float32)
    mean = xt.mean(0)
    xt = xt - mean
    vals, vecs = np.linalg.eigh((xt @ xt.T).astype(np.float64))
    order = np.argsort(vals)[::-1][:k]
    basis = (xt.T @ vecs[:, order]) / np.sqrt(np.maximum(vals[order], 1e-12))
    return ((np.asarray(rows, np.float32) - mean) @ basis).astype(np.float64)


def subject_rows(where, subjects):
    """Per split: (positions in the subject list, rows in that split)."""
    out = {}
    for i, s in enumerate(subjects):
        sp, r = where[s]
        out.setdefault(sp, ([], []))
        out[sp][0].append(i)
        out[sp][1].append(r)
    return {sp: (np.array(p), np.array(r)) for sp, (p, r) in out.items()}


def box_rows(dom, picks, n, cols):
    x = np.empty((n, len(cols)), np.float32)
    for sp, (pos, r) in picks.items():
        x[pos] = dom[sp][np.ix_(r, cols)]
    return x


def box_reads(bank, mask, flat, named, key, prefix, subjects, where, read_many, anchors=()):
    """Every box of one scan (64 components), and the anchor boxes also at 256 components ("|256")."""
    import score223 as SC

    dom = SC.masked_voxels(bank, mask, key)
    picks = subject_rows(where, subjects)
    items = list(named.items())
    res = {}
    for i in range(0, len(items), BATCH):
        tasks = []
        for c, v in items[i:i + BATCH]:
            cols = np.flatnonzero(flat == v)
            train, rows = dom["train"][:, cols], box_rows(dom, picks, len(subjects), cols)
            tasks.append((f"{prefix}|{c}", train, rows))
            if c in anchors:
                tasks.append((f"{prefix}|{c}|{WIDE}", None, wide_pcs(train, rows)))
        res.update(read_many(tasks))
    return res


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S
    import score190 as S90
    import score212 as SC2
    import score235 as S35

    report = {"stage": STAGE, "part": "adni", "margin": MARGIN, "described_margin": DESCRIBED_MARGIN}
    t_start = time.time()

    def save():
        report["seconds"] = round(time.time() - t_start)
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t_start:.0f} s)", flush=True)

    cached = json.loads(Path(a.cached235).read_text())
    if "stopped" in cached:
        stop("stage 235's score.json is a stopped report")
    try:
        published = {d: {g: (cached["comparisons"][d]["R223a"][g]["read"],
                             cached["comparisons"][d]["R223a"][g]["against_read"]) for g in GROUPS} for d in DESIGNS}
    except KeyError as e:
        stop(f"stage 235's score.json lacks its pass A comparison R223a ({e})")

    # G2 (banks), G3 and the grid
    if not S90.same_subjects(a.bank1, a.bank):
        stop("G2: the 1 mm and 2 mm banks do not hold the same subjects in the same order")
    try:
        offsets = S90.grid_offsets(a.bank1, a.bank)
    except SystemExit as e:
        stop(f"G3: {e}")
    report["offsets"] = list(offsets)
    al = S90.alignment(a.bank1, a.bank, offsets)
    report["alignment"] = al
    if not S90.aligned(al):
        stop("G3: alignment fails: "
             + "; ".join(f"{v} r {min(x['r']):.4f} (best shifted {max(x['best_shifted']):.4f})" for v, x in al.items()))
    save()
    note(f"G3 passes: offsets {offsets}; alignment r " + ", ".join(f"{v} {min(x['r']):.4f}" for v, x in al.items()))

    # G2 (subjects and targets) and the readout's targets, as stage 235's pass A
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects, z_re = np.array(list(R.bank_index(a.bank))), z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"G2: stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    n = len(subjects)
    report["subjects"] = int(n)
    unique = R.unique_parts(z, groups, a.jobs)
    splits = K.outer_splits(n)
    worst = 0.0
    for g in GROUPS:
        others = [j for j in range(z.shape[1]) if j not in groups[g]]
        worst = max(worst, float(np.abs(K.base_oof(z[:, others], z[:, groups[g]], splits)
                                        - unique[:, groups[g]]).max()))
    report["base_check"] = {"max_diff": worst}
    if worst > 1e-9:
        stop(f"the fast base does not reproduce stage 156's own parts (largest difference {worst:.1e})")
    lay = S35.Layout(z, unique, groups, splits)
    save()
    note(f"G2 passes: {n} subjects; honest residuals built")

    # the boxes at both sizes (G4)
    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(SET, labels)
    anchors = tuple(a.anchor_boxes.split(",")) if a.anchor_boxes else ANCHORS
    missing = [c for c in anchors if c not in named]
    if missing:
        stop(f"anchor boxes not among the boxes: {missing}")
    if (labels[~domain] >= 0).any():
        stop("a box reaches outside the domain")
    try:
        labels1 = to_1mm(np.where(domain, labels, -1), offsets, -1)
        domain1 = to_1mm(domain, offsets, False)
    except ValueError as e:
        stop(f"G4: {e}")
    flat2, flat1 = labels[domain], labels1[domain1]
    counts = {c: [int((flat2 == v).sum()), int((flat1 == v).sum())] for c, v in named.items()}
    bad = [c for c, (k2, k1) in counts.items() if k1 != 8 * k2 or k2 == 0]
    k2s = np.array([k2 for k2, _ in counts.values()])
    report["voxels"] = {"boxes": len(named), "domain": [int(domain.sum()), int(domain1.sum())],
                        "two_mm": {"min": int(k2s.min()), "median": float(np.median(k2s)), "max": int(k2s.max())},
                        "eight_times": not bad, "anchors": {c: counts[c] for c in anchors}}
    if bad or domain1.sum() != 8 * domain.sum():
        stop(f"G4: 1 mm boxes are not 8 times their 2 mm voxels: {bad[:5]}")
    save()
    note(f"G4 passes: {len(named)} boxes, 1 mm domain {int(domain1.sum())} voxels (8 x {int(domain.sum())})")

    where = R.bank_index(a.bank)

    def read_many(tasks):
        res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(S35.read_both)(name, tr, rows, lay.targets, lay.u, lay.honest, lay.splits)
            for name, tr, rows in tasks)
        bad = [r["name"] for r in res if not r["finite"]]
        if bad:
            stop(f"not finite: {bad[:5]}")
        return {r["name"]: r for r in res}

    sets, res = {}, {}
    for size, bank, mask, flat in (("2mm", a.bank, domain, flat2), ("1mm", a.bank1, domain1, flat1)):
        for view, key in VIEWS.items():
            tag = f"{view}_{size}"
            res.update(box_reads(bank, mask, flat, named, key, tag, subjects, where, read_many, anchors))
            sets[tag] = [f"{tag}|{c}" for c in named]
            for c in anchors:
                sets[f"{tag}|{c}"] = [f"{tag}|{c}"]
                sets[f"{tag}|{c}|{WIDE}"] = [f"{tag}|{c}|{WIDE}"]
            note(f"{tag}: {len(named)} boxes read both ways")
        if size == "2mm":  # G1, before the 1 mm reading
            fam = {(tag, d, g): S35.family(lay, sets[tag], res, d, g)
                   for tag in ("T1_2mm", "FLAIR_2mm") for d in DESIGNS for g in GROUPS}
            checks = [(f"{view} {d} {g}", fam[(f"{view}_2mm", d, g)][0], published[d][g][i])
                      for d in DESIGNS for g in GROUPS for i, view in enumerate(("T1", "FLAIR"))]
            worst = max(checks, key=lambda c: abs(c[1] - c[2]))
            report["read_check"] = {"reads": len(checks), "max_diff": abs(worst[1] - worst[2]), "worst": worst[0]}
            if abs(worst[1] - worst[2]) > READ_TOL:
                stop(f"G1: the 2 mm reads do not reproduce stage 235's ({worst[0]}: {worst[1]:.4f} against "
                     f"{worst[2]:.4f})")
            save()
            note(f"G1 passes: {len(checks)} published reads (largest difference {abs(worst[1] - worst[2]):.1e})")

    fam = {(tag, d, g): S35.family(lay, members, res, d, g) for tag, members in sets.items() for d in DESIGNS
           for g in GROUPS}
    report["reads"] = {d: {tag: {g: fam[(tag, d, g)][0] for g in GROUPS} for tag in sets if "|" not in tag}
                       for d in DESIGNS}
    report["picks"] = {d: {tag: {g: fam[(tag, d, g)][2] for g in GROUPS} for tag in sets if "|" not in tag}
                       for d in DESIGNS}
    report["anchors"] = {d: {tag: {g: fam[(tag, d, g)][0] for g in GROUPS} for tag in sets if "|" in tag}
                         for d in DESIGNS}
    comp = {d: {view: {g: S35.compare(lay, fam, f"{view}_1mm", f"{view}_2mm", g, d, SEED) for g in GROUPS}
                for view in VIEWS} for d in DESIGNS}
    report["comparisons"] = comp
    report["verdicts"] = verdicts(comp["corrected"])
    report["verdicts_described_margin"] = verdicts(comp["corrected"], DESCRIBED_MARGIN)
    report["verdicts_original"] = verdicts(comp["original"])
    report["follows"] = follows(report["verdicts"])
    save()
    note("VERDICTS: " + "; ".join(f"{rule} " + ", ".join(f"{g} {report['verdicts'][rule][g]}" for g in RULE_GROUPS)
                                  for rule in RULES))


def f3(x):
    return f"{x:+.3f}"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = ["== Stage 243, ADNI: the boxes' own-part reads at 1 mm against 2 mm, T1 and FLAIR read apart"]
    if "alignment" in rep:
        lines.append(f"-- G3: offsets {rep['offsets']}; alignment r " + ", ".join(
            f"{v} {min(x['r']):.4f} (best one-voxel shift {max(x['best_shifted']):.4f}, old grid "
            f"{max(x['old_grid']):.4f})" for v, x in rep["alignment"].items()))
    if "voxels" in rep:
        v = rep["voxels"]
        lines.append(f"-- G4: {v['boxes']} boxes, domain {v['domain'][0]} -> {v['domain'][1]} voxels; 2 mm boxes "
                     f"{v['two_mm']['min']}-{v['two_mm']['max']} voxels (median {v['two_mm']['median']:g}); "
                     f"eight times: {v['eight_times']}")
    if "read_check" in rep:
        r = rep["read_check"]
        lines.append(f"-- G1: {r['reads']} published reads of stage 235 reproduced (largest difference "
                     f"{r['max_diff']:.1e}, {r['worst']})")
    if "stopped" in rep:
        lines.append(f"STOPPED: {rep['stopped']}")
        text = "\n".join(lines)
        print(text)
        if summary:
            Path(summary).write_text(text + "\n")
        return 0
    lines.append(f"-- {rep['subjects']} subjects; reads (corrected / original):" + "".join(f"{g:>16s}" for g in GROUPS))
    for tag in (f"{v}_{s}" for v in VIEWS for s in SIZES):
        lines.append(f"   {tag:10s}" + "".join(f"   {rep['reads']['corrected'][tag][g]:+.3f} / "
                                              f"{rep['reads']['original'][tag][g]:+.3f}" for g in GROUPS))
    for rule, view in RULES.items():
        for g in GROUPS:
            c = rep["comparisons"]["corrected"][view][g]
            o = rep["comparisons"]["original"][view][g]
            head = f"rule {rule} {view} {g}" if g in RULE_GROUPS else f"described {view} {g}"
            lines.append(f"-- {head} (1 mm minus 2 mm, corrected): {f3(c['gain'])} [{f3(c['interval'][0])}, "
                         f"{f3(c['interval'][1])}] -> {call(c['gain'], c['interval'])} (at .02: "
                         f"{call(c['gain'], c['interval'], DESCRIBED_MARGIN)}); original {f3(o['gain'])} "
                         f"[{f3(o['interval'][0])}, {f3(o['interval'][1])}]")
    for tag, picks in rep["picks"]["corrected"].items():
        lines.append(f"-- chosen boxes, {tag}: " + "; ".join(
            f"{g} " + ",".join(sorted(set(p.split('|')[1] for p in picks[g]))) for g in GROUPS))
    for tag, reads in sorted(rep["anchors"]["corrected"].items()):
        lines.append(f"-- anchor {tag}: " + ", ".join(f"{g} {reads[g]:+.3f}" for g in GROUPS))
    v = rep["verdicts"]
    lines.append("VERDICTS: " + "; ".join(f"{rule} ({RULES[rule]}) " + ", ".join(f"{g} {v[rule][g]}"
                                                                              for g in RULE_GROUPS) for rule in RULES)
                 + f"; what follows: {rep['follows']}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("path")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        return rules(a.path, a.summary)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for k in ("bank", "bank1", "work", "parcels", "cached235"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--anchor-boxes", help="comma-separated box names (default: 214, 121 and 028)")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
