"""Stage 255 (rules in causal/stage255/NOTES.md, written 17 Dec 2026 about 17:20 before this code or any result): is
stage 240's joined-seed gain, or each C seed's own part, scanner content rather than anatomy? Rule S re-reads stage 240's
held-out Delta_J with the acquisition labels removed from codes and targets inside each readout fold (core255's arms);
rule A runs stage 106's acquisition audit on each seed's own part. C is stage 131's three 2 mm 20-unit seeds, CV stage
220's V100 replica (described).

  python score255.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV [--jobs N]  # cluster
  python score255.py rules SCORE [--summary TXT]                                                      # PC or cluster

Run with PYTHONPATH=<stage255>:<stage240>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:
out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects: no IDs, codes or labels.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import batches as B
import core240 as C
import core255 as K
import memorisation as MEM

SEEDS = K.SEEDS
P1 = "adni_n4_96_codebatch_predict1"
RUNS = {"C": f"stage131/exports/{P1}_c20_20k_j3_s{{}}.npz",  # stage 131
        "CV": f"stage220/exports/{P1}_c20_20k_j3_v100_s{{}}.npz"}  # stage 220: the same recipe on V100s
GROUPS = ("C", "CV")
# Stage 240's held-out values (run/score.json; a test checks them against the file). G1 reads C's; CV's are described.
REF_240 = {
    "whole": {"M": {"C": 0.18615380548752494, "C_S": 0.18833185871835842, "C_J": 0.2158960616055563,
                    "CV": 0.18252475823652334, "CV_S": 0.18157304198084598, "CV_J": 0.2158968580502747},
              "delta": {"J": 0.02974225611803133, "K": 0.002178053230833445,
                        "CV_J": 0.03337209981375138, "CV_K": -0.0009517162556774121}},
    "own": {"M": {"C": 0.09351959627767095, "C_S": 0.09169216731867345, "C_J": 0.12327377189325472,
                  "CV": 0.09340067838752572, "CV_S": 0.08728896258313051, "CV_J": 0.12400639553701177},
            "delta": {"J": 0.029754175615583744, "K": -0.0018274289589975048,
                      "CV_J": 0.030605717149486043, "CV_K": -0.006111715804395212}},
}
READABLE_240 = {"whole": 192, "own": 37}
G1_TOL = 1e-6
G1_KEYS = {"M": ("C", "C_S", "C_J"), "delta": ("J",)}  # C's M(W), M(S), M(J) and Delta_J (implementation notes)
G2_SHARE = 0.95


def seed_labels(group, part=""):
    return [f"{group}_{part}_s{s}" if part else f"{group}_s{s}" for s in SEEDS]


def plan(groups_present=GROUPS):
    """Groups (name -> representation labels) and contrasts (name -> (minuend, subtrahend)): C's carry stage 240's
    names (K, J), CV's are prefixed."""
    groups, contrasts = {}, {}
    for g in groups_present:
        pre = "" if g == "C" else f"{g}_"
        groups.update({g: seed_labels(g), f"{g}_S": seed_labels(g, "S"), f"{g}_J": [f"{g}_J"]})
        contrasts.update({f"{pre}K": (f"{g}_S", g), f"{pre}J": (f"{g}_J", g)})
    return groups, contrasts


def g1_gaps(none):
    gaps = {}
    for t in REF_240:
        for kind, keys in G1_KEYS.items():
            for k in keys:
                gaps[f"{t} {kind} {k}"] = abs(none[t][kind][k][K.RULE_SET]["point"] - REF_240[t][kind][k])
    return gaps


def g1_described(none):
    """CV's values against stage 240's (described, not a gate)."""
    return {f"{t} {kind} {k}": abs(none[t][kind][k][K.RULE_SET]["point"] - REF_240[t][kind][k])
            for t in REF_240 for kind in ("M", "delta") for k in REF_240[t][kind] if k.startswith("CV")}


def compact(stats):
    """A table's M and deltas on both sets (no per-measure values)."""
    return {"readable": stats["readable"], "M": stats["M"], "delta": stats["delta"]}


def study_modules():
    """Every loaded module from the study's folders (out/): name -> [path from the repository root, sha256 prefix]."""
    root = os.getcwd()
    out = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and os.path.abspath(f).startswith(os.path.join(root, "out") + os.sep):
            out[name] = [os.path.relpath(f, root), hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]]
    return out


def audit_view(audit, subset="all", part="own"):
    """seed -> view -> label for one subset and part of rule A's audit."""
    return {s: rows[part] for s, rows in audit.get(subset, {}).items()}


def o_minus_s(audit, subset="all", labels=K.ACQUISITION):
    """Per label and view, the seeds' median of O's accuracy minus S's (described)."""
    out = {}
    rows = audit.get(subset, {})
    for name in labels:
        for view in K.VIEWS:
            d = [r["own"][view][name]["balanced_accuracy"] - r["shared"][view][name]["balanced_accuracy"]
                 for r in rows.values() if name in r["own"].get(view, {}) and name in r["shared"].get(view, {})]
            if d:
                out.setdefault(name, {})[view] = float(np.median(d))
    return out


def analyse(codes, n_train, reps, ids, rows_tr, rows_he, x_tr, x_he, info, jobs, save=lambda r: None, log=print):
    """Everything after loading: the split, A_none and gate G1, the labels and gate G2, the arms, rules S and A."""
    from joblib import Parallel, delayed, parallel_backend

    import adni_audit as AU

    result = {"gates": {}, "split": {}}
    labels = MEM.fold_labels(n_train)
    parts_of = {}
    for g in GROUPS:
        t = time.time()
        parts, _ = C.split({s: codes[f"{g}_s{s}"] for s in SEEDS}, labels)
        parts_of[g] = parts
        reps.update(C.derived(parts, prefix=f"{g}_"))
        log(f"split {g}: {time.time() - t:.0f} s")
    groups, contrasts = plan()
    needed = [lab for labs in groups.values() for lab in labs]
    sub = {lab: reps[lab] for lab in needed}

    t = time.time()
    none, masks, pers_none = K.none_arm(sub | {"image": reps["image"]}, rows_tr, rows_he, x_tr, x_he,
                                        groups | {"image": ["image"]}, contrasts)
    gaps = g1_gaps(none)
    counts_ok = all(none[t_]["readable"] == READABLE_240[t_] for t_ in READABLE_240)
    ok = counts_ok and max(gaps.values()) <= G1_TOL
    result["gates"]["G1"] = {"pass": ok, "gaps": gaps, "readable": {t_: none[t_]["readable"] for t_ in none
                                                                     if t_ != "subjects"},
                             "readable as stage 240": counts_ok, "CV (described)": g1_described(none)}
    result["A_none"] = {t_: compact(none[t_]) for t_, _ in K.TABLES}
    log(f"A_none: {time.time() - t:.0f} s; gate G1 (C's M(W), M(S), M(J), Delta_J against stage 240's, within "
        f"{G1_TOL}; readable {READABLE_240}): {'pass' if ok else 'FAIL'}; largest gap {max(gaps.values()):.2e}")
    save(result)

    ids_tr, ids_he = np.asarray(ids[0])[rows_tr], np.asarray(ids[1])[rows_he]
    lab_tr = np.array([s in info for s in ids_tr])
    lab_he = np.array([s in info for s in ids_he])
    n_ro = len(ids_tr) + len(ids_he)
    share = float((lab_tr.sum() + lab_he.sum()) / n_ro)
    result["gates"]["G2"] = {"pass": share >= G2_SHARE, "labelled share": share,
                             "unlabelled": int(n_ro - lab_tr.sum() - lab_he.sum())}
    log(f"gate G2 (acquisition labels for at least {G2_SHARE:.0%} of the {n_ro} readout subjects): "
        f"{'pass' if share >= G2_SHARE else 'FAIL'}; {share:.4f}")
    rows_tr_l, rows_he_l = rows_tr[lab_tr], rows_he[lab_he]
    x_tr_l, x_he_l = x_tr[lab_tr], x_he[lab_he]
    if share < 1.0:
        t = time.time()
        ref, _, _ = K.none_arm(sub, rows_tr_l, rows_he_l, x_tr_l, x_he_l, groups, contrasts, readable=masks)
        result["A_none labelled"] = {t_: compact(ref[t_]) for t_, _ in K.TABLES}
        log(f"A_none on the {len(rows_tr_l) + len(rows_he_l)} labelled subjects (this stage's reference): "
            f"{time.time() - t:.0f} s")
    acq, classes, pooled = K.acquisition_design(info, list(ids_tr[lab_tr]) + list(ids_he[lab_he]))
    result["design"] = {"columns": int(acq.shape[1]), "classes": classes, "pooled share": pooled,
                        "subjects": {"train": int(len(rows_tr_l)), "heldout": int(len(rows_he_l))}}
    log(f"acquisition design: {acq.shape[1]} columns; classes {classes}; pooled shares "
        + ", ".join(f"{k} {v:.3f}" for k, v in pooled.items()))
    save(result)

    t = time.time()
    x_meas = np.vstack([x_tr_l, x_he_l])
    ys, pred = K.arm_predictions(sub, needed, rows_tr_l, rows_he_l, x_meas, acq)
    arms, pers = {}, {}
    for arm in K.ARMS:
        arms[arm], pers[arm] = K.arm_statistics(ys[arm], pred[arm], len(rows_tr_l), masks, groups, contrasts,
                                                x_meas.shape[1])
        result[arm] = {t_: compact(arms[arm][t_]) for t_, _ in K.TABLES}
        log(f"{arm}: held-out " + "; ".join(
            f"{t_} M(W) {arms[arm][t_]['M']['C'][K.RULE_SET]['point']:.4f} M(J) "
            f"{arms[arm][t_]['M']['C_J'][K.RULE_SET]['point']:.4f} Delta_J "
            f"{arms[arm][t_]['delta']['J'][K.RULE_SET]['point']:+.4f}" for t_, _ in K.TABLES))
    log(f"arms: {time.time() - t:.0f} s")
    whole_mw = arms["A_both"]["whole"]["M"]["C"][K.RULE_SET]["point"]
    whole_mw_cv = arms["A_both"]["whole"]["M"]["CV"][K.RULE_SET]["point"]
    result["rule S"] = {t_: K.rule_s(arms["A_both"][t_], pers["A_both"][t_], masks[t_], t_, whole_mw)
                        for t_, _ in K.TABLES}
    result["CV rule S (described)"] = {t_: K.rule_s(arms["A_both"][t_], pers["A_both"][t_], masks[t_], t_,
                                                    whole_mw_cv, w="CV", j="CV_J") for t_, _ in K.TABLES}
    result["shifts"] = {}
    for t_, _ in K.TABLES:
        sh = {}
        for g, j in (("C", "C_J"), ("CV", "CV_J")):
            sh[f"{g} A_tgt - A_fold"] = K.shift(pers["A_tgt"][t_], pers["A_fold"][t_], masks[t_], g, j)
            sh[f"{g} A_both - A_fold"] = K.shift(pers["A_both"][t_], pers["A_fold"][t_], masks[t_], g, j)
            if share == 1.0:  # the same subjects and resamples as A_none
                sh[f"{g} A_fold - A_none"] = K.shift(pers["A_fold"][t_], pers_none[t_], masks[t_], g, j)
        result["shifts"][t_] = sh
    for t_, r in result["rule S"].items():
        log(f"rule S {t_}: {r['verdict']}" + (f" ({r['form']} margin {r['margin']:.4f}; value "
                                               f"{r['value']['point']:.4f} [{r['value']['lo']:.4f}, "
                                               f"{r['value']['hi']:.4f}])" if "form" in r else f" ({r.get('why')})"))
    save(result)

    t = time.time()
    ids_all = np.concatenate([np.asarray(ids[0]), np.asarray(ids[1])])
    n_all = len(ids_all)
    subsets = {"all": np.ones(n_all, bool), "train": np.arange(n_all) < n_train, "new": np.arange(n_all) >= n_train}
    tasks, meta = K.audit_tasks(parts_of["C"], ids_all, info, subsets)
    log(f"rule A: {len(tasks)} logistic audits; subjects " + ", ".join(f"{k} {v['subjects']}" for k, v in meta.items()))
    with parallel_backend("loky", inner_max_num_threads=1):  # one BLAS thread per worker, whatever the job's env says
        scores = Parallel(n_jobs=jobs)(delayed(AU.balanced)(x, y) for _, x, y in tasks)
    audit = K.audit_results([key for key, _, _ in tasks], scores, meta)
    carried = K.carries(audit_view(audit))
    result["rule A"] = {"audit": audit, "subsets": meta, "carries": carried, "reading": K.reading_a(carried),
                        "O minus S (described)": o_minus_s(audit),
                        "shares (described)": K.shares(parts_of["C"], ids_all, info, subsets["all"])}
    log(f"rule A: {time.time() - t:.0f} s; {result['rule A']['reading']}")
    return result


def score(out, a):
    import adni_anchors as A
    import adni_audit as AU
    import own_parts as O
    import shared_measures as SM

    t0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    found = {f"{g}_s{s}": Path(a.adni) / run.format(s) for g, run in RUNS.items() for s in SEEDS}
    codes, missing, (n_train, n_new) = B.load(found)
    log(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects")
    if missing:
        raise SystemExit(f"missing exports: {missing}")
    reps, ids = A.representations({k: str(found[k]) for k in codes}, {}, [], a.bank2)
    for k, (tr, ne) in codes.items():  # the split and the readout read the same arrays
        if not (np.array_equal(np.asarray(reps[k][3], np.float64), tr)
                and np.array_equal(np.asarray(reps[k][4], np.float64), ne)):
            raise SystemExit(f"{k}: batches.load and adni_anchors.representations disagree")
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    log(f"loaded the table: {len(names)} measures; {len(rows_tr)} training and {len(rows_he)} held-out subjects")
    info, selection = AU.subjects(a.manifest, a.anchors)
    log(f"acquisition labels for {len(info)} subjects of the manifest")
    result = {"subjects": {"train": n_train, "new": n_new, "readout_train": len(rows_tr),
                           "readout_heldout": len(rows_he), "measures": len(names)},
              "label selection": dict(selection), "loaded": sorted(codes)}

    def save(r):
        Path(out).write_text(json.dumps(result | r, indent=1, default=float))

    result |= analyse(codes, n_train, reps, ids, np.asarray(rows_tr), np.asarray(rows_he), x_tr, x_he, info, a.jobs,
                      save=save, log=log)
    result["modules"] = study_modules()
    result["seconds"] = round(time.time() - t0)
    save({})
    log(f"SCORE {out}")


# --- the rules (PC or cluster) ---------------------------------------------------------------------------------------


def fmt(s, signed=False):
    f = "{:+.4f}" if signed else "{:.4f}"
    return f"{f.format(s['point'])} [{f.format(s['lo'])}, {f.format(s['hi'])}]"


def arm_line(sc, arm, table, g="C"):
    a = sc.get(arm, {}).get(table)
    if not a:
        return None
    pre = "" if g == "C" else f"{g}_"
    m, d = a["M"], a["delta"]
    return (f"   {arm:6s} M(W) {fmt(m[g][K.RULE_SET])}, M(S) {m[f'{g}_S'][K.RULE_SET]['point']:.4f}, M(J) "
            f"{m[f'{g}_J'][K.RULE_SET]['point']:.4f}; Delta_J {fmt(d[f'{pre}J'][K.RULE_SET], True)}, Delta_K "
            f"{fmt(d[f'{pre}K'][K.RULE_SET], True)}")


def rule_line(r):
    if "form" not in r:
        return f"rule S -> {r['verdict']} ({r.get('why')})"
    what = "Delta_J" if r["form"] == "fixed" else "Delta_J / M(W)"
    where = "inside" if r["form"] == "fixed" else "outside"
    return (f"rule S: M(W) {r['M(W)']:.4f} is {where} N0R's range, so the {r['form']} margin: {what} "
            f"{fmt(r['value'], True)} against {r['margin']:.4f} -> {r['verdict']}")


def rules(score_path, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    g = sc.get("gates", {})
    passed = {k: bool(g.get(k, {}).get("pass")) for k in ("G1", "G2")}
    read = all(passed.values())
    res = {"gates": passed, "tables": {}, "rule A": None}
    lines = ["Stage 255: is stage 240's joined-seed gain, or each C seed's own part, scanner content rather than "
             "anatomy? (rules in causal/stage255/NOTES.md)"]
    gl = []
    if "G1" in g:
        gl.append(f"G1 (stage 240's readout reproduced within {G1_TOL}) {'pass' if passed['G1'] else 'FAIL'} "
                  f"(largest gap {max(g['G1']['gaps'].values()):.1e}; readable {g['G1']['readable']})")
    if "G2" in g:
        gl.append(f"G2 (labels for at least {G2_SHARE:.0%} of readout subjects) {'pass' if passed['G2'] else 'FAIL'} "
                  f"({g['G2']['labelled share']:.4f}; {g['G2']['unlabelled']} without)")
    lines.append("gates: " + "; ".join(gl))
    lines.append("margins (stage 249, uncalibrated N0R): " + "; ".join(
        f"{t} m_J' {K.MARGINS[t]:.4f}, ratio {K.RATIO_MARGINS[t]:.3f}, N0R M(W) range "
        f"{K.N0R_RANGE[t][0]:.3f}-{K.N0R_RANGE[t][1]:.3f}" for t, _ in K.TABLES))
    if "design" in sc:
        d = sc["design"]
        lines.append(f"acquisition design: {d['columns']} columns; classes "
                     + ", ".join(f"{k} {v}" for k, v in d["classes"].items()) + "; pooled shares "
                     + ", ".join(f"{k} {v:.3f}" for k, v in d["pooled share"].items()))
    if not read:
        lines.append("a gate failed: nothing is read (the rules' 'Gates')")
    for table, _ in K.TABLES:
        lines.append(f"{'whole table' if table == 'whole' else 'own parts (k = 5)'}, held-out subjects "
                     f"(C; readable {sc.get('A_none', {}).get(table, {}).get('readable', '?')}):")
        for arm in ("A_none", "A_none labelled", *K.ARMS):
            ln = arm_line(sc, arm, table)
            if ln:
                lines.append(ln)
        r = sc.get("rule S", {}).get(table)
        if r:
            lines.append("   " + rule_line(r))
            if read:
                text = K.reading_s(r["verdict"], r.get("why"))
                res["tables"][table] = {"verdict": r["verdict"], "reading": text}
                lines.append(f"   READING: {text}")
                if r["verdict"] == "not shown":
                    lines.append("   (stage 240's and 249's rows and notes to be marked where they stand, with the "
                                 "user's OK)")
            else:
                lines.append("   (not read: a gate failed)")
    ra = sc.get("rule A")
    if ra:
        lines.append("rule A (stage 106's audit on each seed's own part O, all labelled split subjects; balanced "
                     "accuracy T1 / FLAIR per seed against the 95th percentile of 100 label shuffles):")
        aud = ra["audit"].get("all", {})
        for name in K.RULE_A_LABELS:
            cells = []
            for s, rows in aud.items():
                o = rows["own"]
                if all(name in o.get(v, {}) for v in K.VIEWS):
                    cells.append(f"s{s} " + " / ".join(f"{o[v][name]['balanced_accuracy']:.3f} "
                                                       f"({o[v][name].get('null95', float('nan')):.3f})"
                                                       for v in K.VIEWS))
            chance = next((rows["own"][K.VIEWS[0]][name]["chance"] for rows in aud.values()
                           if name in rows["own"].get(K.VIEWS[0], {})), float("nan"))
            lines.append(f"   {name} (chance {chance:.3f}): " + "; ".join(cells)
                         + f" -> carried in {ra['carries'].get(name) or 'no view'}")
        if read:
            res["rule A"] = {"carries": ra["carries"], "reading": ra["reading"]}
            lines.append(f"   READING: {ra['reading']}")
    lines.append("described:")
    for table, _ in K.TABLES:
        for name, v in sc.get("shifts", {}).get(table, {}).items():
            lines.append(f"   {table}, held-out: Delta_J shift {name} {fmt(v, True)}")
        for arm in ("A_none", *K.ARMS):
            ln = arm_line(sc, arm, table, "CV")
            if ln:
                lines.append(f"   {table}, CV:" + ln[2:])
        r = sc.get("CV rule S (described)", {}).get(table)
        if r:
            lines.append(f"   {table}, CV: " + rule_line(r))
    if ra:
        for name, views in ra.get("O minus S (described)", {}).items():
            lines.append(f"   rule A, O minus S (seeds' median) {name}: "
                         + ", ".join(f"{v} {x:+.3f}" for v, x in views.items()))
        for sub, meta in ra.get("subsets", {}).items():
            aud = ra["audit"].get(sub, {})
            med = {}
            for name in K.ACQUISITION:
                for part in ("own", "shared", "whole"):
                    vals = [rows[part][v][name]["balanced_accuracy"] for rows in aud.values() for v in K.VIEWS
                            if name in rows[part].get(v, {})]
                    if vals:
                        med.setdefault(name, {})[part] = float(np.median(vals))
            lines.append(f"   rule A, {sub} ({meta['subjects']} subjects), median accuracy O / S / W: "
                         + "; ".join(f"{n} {m.get('own', float('nan')):.3f} / {m.get('shared', float('nan')):.3f} / "
                                     f"{m.get('whole', float('nan')):.3f}" for n, m in med.items()))
        sh = ra.get("shares (described)", {})
        if sh:
            lines.append("   acquisition design's share of each part (5-fold ridge R2, mean over units; T1 / FLAIR): "
                         + "; ".join(f"s{s} " + ", ".join(f"{p} {r[p]['T1']:.3f} / {r[p]['FLAIR']:.3f}"
                                                          for p in ("own", "shared", "whole"))
                                     for s, r in sh.items()))
    text = "\n".join(lines) + "\n"
    if summary_path:
        Path(summary_path).write_text(text)
    print(text, end="")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest"):
        s.add_argument(flag, required=True)
    s.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.summary)


if __name__ == "__main__":
    main()
