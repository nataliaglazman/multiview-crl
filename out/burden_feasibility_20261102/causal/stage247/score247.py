"""Stage 247 (rules in causal/stage247/NOTES.md, written 17 Dec 09:38 before any code or result): does a box's 1 mm-only
part add to its 2 mm part, T1 and FLAIR?

Per box (stage 212's 256) and scan, from the 1 mm bank and stage 245's split (2 mm part: each 2 mm voxel's eight 1 mm
voxels replaced by their mean; 1 mm-only part: the rest), three feature sets fitted on the bank's training subjects:
    p2   the 2 mm part's top 64 components (stage 245's "2 mm part alone");
    pf   together: the 2 mm part's top 64 and the 1 mm-only part's top 64, side by side (128);
    p2w  the width control: the 2 mm part's top 128 components.
Read by stage 235's corrected readout on stage 156's 1,019 subjects, the best box chosen on training folds.
R247, per scan, MTL and DGM: "adds" when pf - p2 >= .035 and pf - p2w >= .035, each with its paired interval above
zero; "less" when pf - p2 <= -.035 with its interval below zero; otherwise "no different".
Gates: G1 stage 245's anchor reads of the 2 mm part and of the 1 mm-only part reproduce within .002; G2 stage 245's
report is not stopped and its offsets are the banks', same subjects in both banks, every 2 mm voxel's eight 1 mm voxels
in the domain and in one box.

Reused unchanged: stage 245's cells, by_cell and split_parts; stage 243's subject_rows, box_rows and wide_pcs; stage
235's Layout, read_both, family and compare; stage 223's masked_voxels; stage 212's parcel_names; stage 190's
grid_offsets and same_subjects; stage 179's subjects_156; stage 156's region_adni (pcs).

    python score247.py OUT.json --bank BANK96 --bank1 BANK192 --work WORK --parcels PARCELS212.NPZ --rep245 S245.json
        [--exports156 ... --ae96 ... --ae96-untrained ... --floors ... --stage150 ... --manifest ... --anchors ...
        --freesurfer ...] [--jobs 30] [--subjects-from-bank]
    python score247.py rules OUT.json [--summary TXT]

Everything written to OUT.json is an aggregate over subjects.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

STAGE = 247
GROUPS = ("VENT", "MTL", "DGM")
RULE_GROUPS = ("MTL", "DGM")
DESIGNS = ("original", "corrected")
VIEWS = {"T1": "t1", "FLAIR": "flair"}
SETS = ("p2", "pf", "p2w")
LABELS = {"p2": "2 mm part (64)", "pf": "together (64 + 64)", "p2w": "2 mm part (128)"}
MARGIN, DESCRIBED_MARGIN = 0.035, 0.02
READ_TOL = 0.002
SEED = 247
SET = "GEO256"
WIDE = 128
BATCH = 60


def call(vs_2mm, vs_width, margin=MARGIN):
    if (vs_2mm["gain"] >= margin and vs_2mm["interval"][0] > 0 and vs_width["gain"] >= margin
            and vs_width["interval"][0] > 0):
        return "adds"
    if vs_2mm["gain"] <= -margin and vs_2mm["interval"][1] < 0:
        return "less"
    return "no different"


def calls(comp, margin=MARGIN):
    """{view: {group: call}} from one design's comparisons {view: {group: {"vs_2mm": ..., "vs_width": ...}}}."""
    return {view: {g: call(comp[view][g]["vs_2mm"], comp[view][g]["vs_width"], margin) for g in RULE_GROUPS}
            for view in comp}


def follows(c):
    hits = [f"{view} {g}" for view in c for g in c[view] if c[view][g] == "adds"]
    if hits:
        return (f"the 1 mm-only detail adds to the 2 mm image ({', '.join(hits)}): a trained 1 mm box model is worth "
                "building; the user decides")
    return "the 1 mm-only signal is a copy of what the 2 mm image shows: 2 mm stays, no 1 mm box model is warranted"


def box_task(view, c, tc, rc, tf, rf, anchor, targets, u, honest, splits):
    """One box: the three feature sets read both ways (stage 235's read_both), and for an anchor box also the 1 mm-only
    part alone (stage 245's read, for G1)."""
    import region_adni as R
    import score235 as S35
    import score243 as S43

    p2 = R.pcs(tc, rc)
    feats = {"p2": p2, "pf": np.hstack([p2, R.pcs(tf, rf)]), "p2w": S43.wide_pcs(tc, rc, WIDE)}
    out = [S35.read_both(f"{view}_{s}|{c}", None, feats[s], targets, u, honest, splits) for s in SETS]
    if anchor:
        out.append(S35.read_both(f"{view}_fine|{c}", tf, rf, targets, u, honest, splits))
    return out


def score(out, a):
    from joblib import Parallel, delayed

    import core235 as K
    import region_adni as R
    import score179 as S
    import score190 as S90
    import score212 as SC2
    import score223 as SC3
    import score235 as S35
    import score243 as S43
    import score245 as S45

    report = {"stage": STAGE, "margin": MARGIN, "described_margin": DESCRIBED_MARGIN, "wide": WIDE}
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

    rep245 = json.loads(Path(a.rep245).read_text())
    if "stopped" in rep245:
        stop("G2: stage 245's score.json is a stopped report")
    try:
        anchors = tuple(rep245["anchor_reads"]["T1"])
        published = {(kind, view, c): rep245[f"{kind}_anchor_reads"][view][c] for kind in ("coarse", "fine")
                     for view in VIEWS for c in anchors}
    except KeyError as e:
        stop(f"G1: stage 245's report lacks its anchor reads ({e})")

    # G2
    if not S90.same_subjects(a.bank1, a.bank):
        stop("G2: the 1 mm and 2 mm banks do not hold the same subjects in the same order")
    offsets = S90.grid_offsets(a.bank1, a.bank)
    if list(offsets) != rep245.get("offsets"):
        stop(f"G2: the banks' offsets {list(offsets)} are not stage 245's {rep245.get('offsets')}")
    report["offsets"] = list(offsets)
    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(SET, labels)
    if any(c not in named for c in anchors):
        stop(f"stage 245's anchor boxes are not among the boxes: {anchors}")
    try:
        domain1, cell1, flat1, _, _ = S45.cells(domain, labels, offsets)
    except ValueError as e:
        stop(f"G2: {e}")
    report["cells"] = {"two_mm": int(domain.sum()), "one_mm": int(domain1.sum()), "boxes": len(named)}
    save()
    note(f"G2 passes: same subjects, offsets {list(offsets)}, {int(domain.sum())} 2 mm voxels each with eight 1 mm "
         "voxels in its box")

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
    lay = S35.Layout(z, R.unique_parts(z, groups, a.jobs), groups, K.outer_splits(n))
    picks = S43.subject_rows(R.bank_index(a.bank), subjects)
    note(f"{n} subjects; honest residuals built")

    items = list(named.items())
    res = {}
    for view, key in VIEWS.items():
        dom = SC3.masked_voxels(a.bank1, domain1, key)
        train = dom["train"]
        report["training_subjects"] = int(len(train))
        for i in range(0, len(items), BATCH):
            tasks = []
            for c, v in items[i:i + BATCH]:
                sc = S45.by_cell(np.flatnonzero(flat1 == v), cell1)
                tc, tf = S45.split_parts(np.asarray(train[:, sc], np.float64))
                rc, rf = S45.split_parts(S43.box_rows(dom, picks, n, sc).astype(np.float64))
                tasks.append((view, c, tc.astype(np.float32), rc.astype(np.float32), tf.astype(np.float32),
                              rf.astype(np.float32), c in anchors))
            done = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
                delayed(box_task)(*t, lay.targets, lay.u, lay.honest, lay.splits) for t in tasks)
            for r in (r for box in done for r in box):
                if not r["finite"]:
                    stop(f"not finite: {r['name']}")
                res[r["name"]] = r
        del dom, train
        # G1 for this scan
        checks = []
        for c in anchors:
            for kind, tag in (("coarse", "p2"), ("fine", "fine")):
                for g in GROUPS:
                    mine = S35.family(lay, [f"{view}_{tag}|{c}"], res, "corrected", g)[0]
                    checks.append((f"{view} {kind} {c} {g}", mine, published[(kind, view, c)][g]))
        w = max(checks, key=lambda t: abs(t[1] - t[2]))
        report.setdefault("read_check", {})[view] = {"reads": len(checks), "max_diff": abs(w[1] - w[2]), "worst": w[0]}
        if abs(w[1] - w[2]) > READ_TOL:
            stop(f"G1: stage 245's anchor reads do not reproduce ({w[0]}: {w[1]:.4f} against {w[2]:.4f})")
        save()
        note(f"{view}: 256 boxes read with three feature sets; G1 passes ({len(checks)} anchor reads of stage 245, "
             f"largest difference {abs(w[1] - w[2]):.1e})")

    fam = {(f"{view}_{s}", d, g): S35.family(lay, [f"{view}_{s}|{c}" for c in named], res, d, g)
           for view in VIEWS for s in SETS for d in DESIGNS for g in GROUPS}
    report["reads"] = {d: {view: {s: {g: fam[(f"{view}_{s}", d, g)][0] for g in GROUPS} for s in SETS}
                           for view in VIEWS} for d in DESIGNS}
    report["picks"] = {view: {s: {g: sorted(set(p.split("|")[1] for p in fam[(f"{view}_{s}", "corrected", g)][2]))
                                  for g in GROUPS} for s in SETS} for view in VIEWS}
    report["anchor_reads"] = {view: {c: {s: {g: S35.family(lay, [f"{view}_{s}|{c}"], res, "corrected", g)[0]
                                             for g in GROUPS} for s in SETS} for c in anchors} for view in VIEWS}
    comp = {d: {view: {g: {"vs_2mm": S35.compare(lay, fam, f"{view}_pf", f"{view}_p2", g, d, SEED),
                           "vs_width": S35.compare(lay, fam, f"{view}_pf", f"{view}_p2w", g, d, SEED),
                           "width_vs_2mm": S35.compare(lay, fam, f"{view}_p2w", f"{view}_p2", g, d, SEED)}
                       for g in GROUPS} for view in VIEWS} for d in DESIGNS}
    report["comparisons"] = comp
    report["calls"] = calls(comp["corrected"])
    report["calls_described_margin"] = calls(comp["corrected"], DESCRIBED_MARGIN)
    report["calls_original"] = calls(comp["original"])
    report["follows"] = follows(report["calls"])
    save()
    note("CALLS: " + "; ".join(f"{view} " + ", ".join(f"{g} {report['calls'][view][g]}" for g in RULE_GROUPS)
                               for view in VIEWS))


def f3(x):
    return f"{x:+.3f}"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = ["== Stage 247, ADNI: does a box's 1 mm-only part add to its 2 mm part? (together against the 2 mm part)"]
    if "cells" in rep:
        c = rep["cells"]
        lines.append(f"-- G2: offsets {rep['offsets']}; {c['two_mm']} 2 mm voxels, {c['one_mm']} 1 mm voxels, "
                     f"{c['boxes']} boxes")
    for view, r in rep.get("read_check", {}).items():
        lines.append(f"-- G1 {view}: {r['reads']} anchor reads of stage 245 reproduced (largest difference "
                     f"{r['max_diff']:.1e}, {r['worst']})")
    if "stopped" in rep:
        lines.append(f"STOPPED: {rep['stopped']}")
        text = "\n".join(lines)
        print(text)
        if summary:
            Path(summary).write_text(text + "\n")
        return 0
    lines.append(f"-- {rep['subjects']} subjects; {rep['training_subjects']} training subjects fit the components")
    for view in VIEWS:
        lines.append(f"-- reads, {view}, best box (corrected / original):" + "".join(f"{g:>18s}" for g in GROUPS))
        for s in SETS:
            lines.append(f"   {LABELS[s]:22s}" + "".join(
                f"   {rep['reads']['corrected'][view][s][g]:+.3f} / {rep['reads']['original'][view][s][g]:+.3f}"
                for g in GROUPS))
        for g in GROUPS:
            c = rep["comparisons"]["corrected"][view][g]
            head = f"rule R247 {view} {g}" if g in RULE_GROUPS else f"described {view} {g}"
            lines.append(f"-- {head}: together minus 2 mm part {f3(c['vs_2mm']['gain'])} [{f3(c['vs_2mm']['interval'][0])}, "
                         f"{f3(c['vs_2mm']['interval'][1])}]; together minus width control {f3(c['vs_width']['gain'])} "
                         f"[{f3(c['vs_width']['interval'][0])}, {f3(c['vs_width']['interval'][1])}]; width control minus "
                         f"2 mm part {f3(c['width_vs_2mm']['gain'])}"
                         + (f" -> {rep['calls'][view][g]} (at .02: {rep['calls_described_margin'][view][g]}; original: "
                            f"{rep['calls_original'][view][g]})" if g in RULE_GROUPS else ""))
        for s in SETS:
            lines.append(f"-- chosen boxes, {view} {LABELS[s]}: " + "; ".join(
                f"{g} {','.join(rep['picks'][view][s][g])}" for g in GROUPS))
        for c, sets in rep["anchor_reads"][view].items():
            lines.append(f"-- anchor {view} {c}: " + "; ".join(
                f"{LABELS[s]} " + ", ".join(f"{g} {sets[s][g]:+.3f}" for g in GROUPS) for s in SETS))
    lines.append("CALLS (R247): " + "; ".join(f"{view} " + ", ".join(f"{g} {rep['calls'][view][g]}" for g in RULE_GROUPS)
                                             for view in VIEWS) + f"; what follows: {rep['follows']}")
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
    for k in ("bank", "bank1", "work", "parcels", "rep245"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
