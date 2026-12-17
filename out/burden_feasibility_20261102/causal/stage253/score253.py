"""Stage 253 (rules in causal/stage253/NOTES.md, written 17 Dec 2026 before this code or any result): do code batches
built in the gauge the exports use change what the ADNI recipe learns? Arm G (stage 220's recipe with every code-batch
rebuild coded in the recomputed gauge) against CV: rule A (agreement, a_new on the 431 new subjects) and rule M
(stage 240's M on the 272 held-out subjects, both tables), with stage 246's simulated margins; gates G, T, R and L; the
described values. Stage 246's score246.py with this stage's arms: no cohorts, joined seeds or step-50,000 reading.

  python score253.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV
  python score253.py rules SCORE [--finals TXT] [--summary TXT]

score runs on the cluster (CPU) with PYTHONPATH=<stage253>:<stage187>:<stage90>:out/burden_feasibility_20261102:
out/regional_pilot_20261028/shim:.; rules on the cluster or the PC. Everything written is an aggregate over subjects.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

import batches as B
import core240 as C
import core246 as K
import memorisation as MEM
import recon_check as RC
import seed_stability as S

SEEDS = (42, 1, 2)
P1 = "adni_n4_96_codebatch_predict1"
RUN_G = P1 + "_c20_20k_j3_regauge_s{}"  # job_train253.sh's runs
RUN_CV = P1 + "_c20_20k_j3_v100_s{}"
RUN_C = P1 + "_c20_20k_j3_s{}"
RUNS = {"G": "stage253/exports/" + RUN_G + ".npz",  # the arm: step 20,000
        "CV": "stage220/exports/" + RUN_CV + ".npz",  # the reference
        "C": "stage131/exports/" + RUN_C + ".npz"}  # gate G; described
ARMS = tuple(RUNS)
REF = "CV"
MIN_SEEDS = 2  # gate T
SPLIT = ("G", "CV")  # stage 188's split, for memorisation (described)
CONTRASTS = {"M": ("G", "CV"), "M_C": ("C", "CV")}
GATE_G = {"a_new": 0.658262, "s": 0.565616}  # stage 219's score.json: C on the new subjects
GATE_G_M = {"whole": 0.186154, "own": 0.093520}  # stage 240's G1 (stage 205's): C's M on the held-out subjects
GATE_TOL = 0.002
GATE_L = 0.5  # training InfoNCE (50-step average) at step 20,000 at most half its step-50 value
FIRST, LAST = 50, 20000
MAIN_ROWS = 1121
REBUILDS = tuple(range(1, LAST, 500))  # --code-batches 500: steps 1, 501, ..., 19,501 (gate R)
# stage 246's simulation (causal/stage246/sim/margins.json "margins"), recorded in NOTES.md before this scorer runs (a
# test checks both); m_s and m_R for scale only
MARGINS = {"m_A": 0.06852032008849428, "m_s": 0.06727387344903091, "m_R": 0.08574359113631823, "m_M_whole": 0.01,
           "m_M_own": 0.01}
LEVELS = (0.9, 0.5)  # stage 184's shared-direction counts
A_NAMES = {"more": "the export's gauge, more agreement", "level": "level", "less": "the export's gauge, less agreement",
           "described": "described"}
READINGS = {
    "none": "the stored gauge's batches do not change what the recipe learns, within what three seeds per arm can see "
    "(about .07 in agreement and .01 in anatomy): the ADNI stages built on the recipe stand as read; new trainer copies "
    "rebuild in the recomputed gauge as hygiene, and no stage is rerun for it",
    "better": "batches in the export's gauge improve the recipe: the stored gauge held it back; G's rebuild becomes the "
    "recipe's for new stages, and the handoff lists the ADNI verdicts that rest on the values G moves",
    "worse": "the stored gauge's batches did better: described, plain explanations first; the recipe is kept",
    "described": "described",
}


def reading(verdicts):
    """The reading together over rule A's verdict and rule M's on each table (NOTES.md)."""
    v = list(verdicts)
    if v and all(x == "level" for x in v):
        return "none"
    if "more" in v and "less" not in v:
        return "better"
    if "less" in v and "more" not in v:
        return "worse"
    return "described"


def paths(root):
    return {f"{g}_s{s}": Path(root) / run.format(s) for g, run in RUNS.items() for s in SEEDS}


def labels_of(codes, arm):
    return [k for k in codes if S.side_of(k) == arm]


# --- the score (cluster) ----------------------------------------------------------------------------------------------


def directions(pairs, level, readout=K.READOUT):
    """Stage 184's count, as stage 233 reads it: per pair the directions of the target whose explained share is at
    least ``level`` (views averaged); median and range over the pairs."""
    vals = [float(np.mean([np.sum(np.asarray(rec[v][readout]["spectrum"]) >= level) for v in rec]))
            for rec in pairs.values()]
    return {"median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n": len(vals)}


def agreement(new, arms, folds, counts, log=None):
    """core246.agreement's calls (the same pairs, resamples and statistics), plus each arm's shared-direction counts
    from those pairs. new: {"ARM_sSEED": (2, n, d)} on the new subjects."""
    pairs, boots, _ = S.plan_pairs(RC.with_swaps(new), RC.cross_plan(list(new), arms), folds, counts, S.READOUTS,
                                   log=log)
    stats = K.stats_of(pairs, boots, arms, REF)
    for x, row in stats["arms"].items():
        a_new = RC.cross_sets(pairs, boots, x)["a_new"][0]
        row["directions"] = {str(level): directions(a_new, level) for level in LEVELS}
    return stats, pairs


def split_stats(parts, info):
    """score240.split_stats: memorisation.measure's numbers from core240.split's parts (one decomposition)."""
    out = {}
    for s in parts:
        row = {"cross_seed": [float(x) for x in info[s]["cross_seed"]],
               "hyper": [{k: float(v) for k, v in h.items()} for h in info[s]["hyper"]]}
        for name in MEM.PARTS:
            a_tr, a_new = MEM.cross_view(*parts[s][name])
            row[name] = {"train": a_tr, "new": a_new, "drop": a_tr - a_new}
        own = row["own"]
        row["memorised_share"] = (1 - max(own["new"], 0.0) / own["train"]) if own["train"] > 0.05 else float("nan")
        out[str(s)] = row
    return out


def plan(present):
    """The anatomy groups (name -> representation labels) and contrasts for the representations present."""
    groups = {}
    for g in ARMS:
        labs = [f"{g}_s{s}" for s in SEEDS if f"{g}_s{s}" in present]
        if len(labs) >= MIN_SEEDS:
            groups[g] = labs
    groups["image"] = ["image"]
    contrasts = {k: v for k, v in CONTRASTS.items() if v[0] in groups and v[1] in groups}
    return groups, contrasts


def study_modules():
    """Every loaded module from the study's folders (out/): name -> [path from the repository root, sha256 prefix]."""
    root = os.getcwd()
    out = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and os.path.abspath(f).startswith(os.path.join(root, "out") + os.sep):
            out[name] = [os.path.relpath(f, root), hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]]
    return out


def score(out, a):
    import adni_anchors as A
    import own_parts as O
    import shared_measures as SM

    t0 = time.time()

    def log(text):
        print(text, flush=True)

    found = paths(a.adni)
    codes, missing, (n_train, n_new) = B.load(found)
    log(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects")
    result = {"subjects": {"train": n_train, "new": n_new}, "missing": missing, "loaded": sorted(codes)}

    def save():
        Path(out).write_text(json.dumps(result, indent=1, default=float))

    save()
    arms = [x for x in ARMS if len(labels_of(codes, x)) >= MIN_SEEDS]
    new = {k: np.ascontiguousarray(v[1]) for k, v in codes.items() if S.side_of(k) in arms}
    result["new"], pairs = agreement(new, arms, S.fold_list(n_new), S.counts_of(n_new), log=True)
    result["pairs_new"] = S.flatten(pairs)
    save()
    log("new subjects: " + "; ".join(f"{x} {json.dumps({k: v['point'] for k, v in d.items()})}"
                                     for x, d in result["new"]["deltas"].items()))
    reps, ids = A.representations({k: str(found[k]) for k in codes}, {}, [], a.bank2)
    for k, (tr, ne) in codes.items():  # the split, the agreement and the readout read the same arrays
        if not (np.array_equal(np.asarray(reps[k][3], np.float64), tr)
                and np.array_equal(np.asarray(reps[k][4], np.float64), ne)):
            raise SystemExit(f"{k}: batches.load and adni_anchors.representations disagree")
    labels = MEM.fold_labels(n_train)
    result["split"] = {}
    for g in SPLIT:
        if all(f"{g}_s{s}" in codes for s in SEEDS):
            t = time.time()
            parts, info = C.split({s: codes[f"{g}_s{s}"] for s in SEEDS}, labels)
            result["split"][g] = split_stats(parts, info)
            for s, row in result["split"][g].items():
                log(MEM.seed_line(f"split {g} seed {s}", row))
            log(f"split {g}: {time.time() - t:.0f} s")
    save()
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    result["subjects"].update(readout_train=len(rows_tr), readout_heldout=len(rows_he))
    log(f"loaded the table: {len(names)} measures; {len(rows_tr)} training and {len(rows_he)} held-out subjects")
    groups, contrasts = plan(reps)
    t = time.time()
    result["anatomy"] = C.anatomy(reps, rows_tr, rows_he, x_tr, x_he, groups, contrasts, names=names, log=log)
    result["anatomy"]["seconds"] = round(time.time() - t)
    result["modules"] = study_modules()
    result["seconds"] = round(time.time() - t0)
    save()
    log(f"SCORE {out}")


# --- the rules (cluster or PC) ----------------------------------------------------------------------------------------

TOP1 = re.compile(r"^step +(\d+) val top-1 ([0-9.]+) \(train ([0-9.]+)\).*held-out loss ([0-9.]+)")
TRAIN_LOSS = re.compile(r"^step +(\d+) ((?:[a-z_]+ [0-9.]+ )+)[0-9.]+s/step")
REBUILD = re.compile(r"^step +(\d+) rebuild gauge recomputed over (\d+) training subjects; running statistics from it: "
                     r"T1 mean shift median ([0-9.]+) p90 ([0-9.]+) SD, FLAIR mean shift median ([0-9.]+) p90 "
                     r"([0-9.]+) SD$")


def finals_of(text):
    """The job's finals.txt ("RUN: line") -> {run: {step: {...}, "rebuilds": {step: {...}}}}."""
    out = {}
    for line in text.splitlines():
        if ": " not in line:
            continue
        run, rest = line.split(": ", 1)
        rec = out.setdefault(run, {})
        if m := REBUILD.match(rest):
            rec.setdefault("rebuilds", {})[int(m[1])] = {
                "n": int(m[2]), "T1": {"median": float(m[3]), "p90": float(m[4])},
                "FLAIR": {"median": float(m[5]), "p90": float(m[6])}}
        elif m := TOP1.match(rest):
            rec.setdefault(int(m[1]), {}).update(top1_new=float(m[2]), top1_train=float(m[3]), heldout=float(m[4]))
        elif m := TRAIN_LOSS.match(rest):
            words = m[2].split()
            rec.setdefault(int(m[1]), {})["train"] = {words[i]: float(words[i + 1]) for i in range(0, len(words), 2)}
    return out


def gates(sc, finals):
    """G (the scorers), T (training), R (the rebuilds) and L (learning), with their details."""
    arms = sc.get("new", {}).get("arms", {})
    an = sc.get("anatomy", {})
    g_values = {k: arms.get("C", {}).get(k, {}).get("median") for k in GATE_G}
    g_values.update({f"M_{t}": an.get(t, {}).get("M", {}).get("C", {}).get(C.RULE_SET, {}).get("point")
                     for t in GATE_G_M})
    want = {**GATE_G, **{f"M_{t}": v for t, v in GATE_G_M.items()}}
    g = all(g_values[k] is not None and abs(g_values[k] - v) <= GATE_TOL for k, v in want.items())
    loaded_g = [k for k in sc.get("loaded", []) if S.side_of(k) == "G"]
    loaded_cv = [k for k in sc.get("loaded", []) if S.side_of(k) == "CV"]
    t = len(loaded_g) >= MIN_SEEDS and len(loaded_cv) >= MIN_SEEDS and "G" in sc.get("new", {}).get("deltas", {})
    r_detail, l_detail = {}, {}
    for label in loaded_g:
        rec = finals.get(RUN_G.format(label.split("_s")[1]), {})
        rebuilds = rec.get("rebuilds", {})
        r_detail[label] = {"lines": len(rebuilds),
                           "passes": tuple(sorted(rebuilds)) == REBUILDS
                           and all(r["n"] == MAIN_ROWS for r in rebuilds.values())}
        first = rec.get(FIRST, {}).get("train", {}).get("global")
        last = rec.get(LAST, {}).get("train", {}).get("global")
        l_detail[label] = {"first": first, "last": last,
                           "passes": first is not None and last is not None and last <= GATE_L * first}
    r = bool(r_detail) and all(x["passes"] for x in r_detail.values())
    lg = bool(l_detail) and all(x["passes"] for x in l_detail.values())
    return {"G": g, "G_values": g_values, "T": t, "R": r, "R_detail": r_detail, "L": lg, "L_detail": l_detail}


def fmt(d, signed=True):
    f = "{:+.3f}" if signed else "{:.3f}"
    return (f.format(d["point"]) + (f" [{f.format(d['lo'])}, {f.format(d['hi'])}]" if "lo" in d else "")) if d else "n/a"


def rules(score_path, finals_path=None, summary_path=None, margins=None):
    m = MARGINS if margins is None else margins
    if m is None:
        raise SystemExit("the margins are not recorded (stage 246's sim/margins.json, then MARGINS here)")
    sc = json.loads(Path(score_path).read_text())
    finals = finals_of(Path(finals_path).read_text()) if finals_path and Path(finals_path).exists() else {}
    g = gates(sc, finals)
    new = sc.get("new", {})
    deltas, arms, an = new.get("deltas", {}), new.get("arms", {}), sc.get("anatomy", {})
    out = {"margins": m, "gates": g}
    lines = ["Stage 253: do code batches built in the gauge the exports use (arm G) change what the ADNI recipe learns? "
             "(rules in causal/stage253/NOTES.md)",
             f"subjects {sc['subjects']}; loaded {len(sc['loaded'])}; missing {sc['missing'] or 'none'}",
             "margins (stage 246's simulation): " + ", ".join(f"{k} {v:.4f}" for k, v in m.items())
             + " (m_s and m_R for scale)",
             f"gate G (C's a_new, s and M against stages 219 and 240, within {GATE_TOL}): "
             f"{'passes' if g['G'] else 'FAILS'} ({json.dumps(g['G_values'])})",
             f"gate T (at least {MIN_SEEDS} G and CV seeds exported, same subjects): {'passes' if g['T'] else 'FAILS'}",
             f"gate R (each G log recomputes the gauge over {MAIN_ROWS} training subjects at all {len(REBUILDS)} "
             f"rebuilds): {'passes' if g['R'] else 'FAILS'} ({json.dumps(g['R_detail'])})",
             "gate L (training InfoNCE at step 20,000 at most half its step-50 value): "
             + ("passes" if g["L"] else "FAILS") + " ("
             + ", ".join(f"{k} {r['first']} -> {r['last']}" for k, r in g["L_detail"].items()) + ")"]
    ok = all(g[k] for k in ("G", "T", "R", "L"))
    out["gates_pass"] = ok
    if ok:
        a = K.verdict(deltas["G"]["A"], m["m_A"], "A")
        out["A"] = a
        lines += ["", f"RULE A: {A_NAMES[a].upper()} (D_A = a_new(G) - a_new(CV) = {fmt(deltas['G']['A'])}; G "
                      f"{arms['G']['a_new']['median']:.3f}, CV {arms['CV']['a_new']['median']:.3f})"]
        out["M"] = {}
        for table, _ in C.TABLES:
            if table not in an or "M" not in an[table]["delta"]:
                out["M"][table] = "not read"
                lines.append(f"RULE M ({table}): not read (no anatomy)")
                continue
            d = an[table]["delta"]["M"][C.RULE_SET]
            v = K.verdict(d, m[f"m_M_{table}"], "M")
            out["M"][table] = v
            lines.append(f"RULE M ({'whole table' if table == 'whole' else 'own parts'}): {v.upper()} (D_M = M(G) - "
                         f"M(CV) = {fmt(d)}; G {an[table]['M']['G'][C.RULE_SET]['point']:.4f}, CV "
                         f"{an[table]['M']['CV'][C.RULE_SET]['point']:.4f})")
        out["reading"] = reading([a] + [out["M"].get(t, "not read") for t, _ in C.TABLES])
        lines.append(f"READING: {READINGS[out['reading']]}")
    else:
        lines += ["", "A GATE FAILS: nothing is read."]
    lines += ["", "described (new subjects; a_new same view, s across views and seeds, w across views within a seed, "
                  "a_new - s scan-specific, s / w; directions another seed predicts at R2 >= .9 / >= .5):"]
    for x, row in arms.items():
        dirs = row["directions"]
        lines.append(f"   {x}: a_new {row['a_new']['median']:.3f}, s {row['s']['median']:.3f}, w {row['w']['median']:.3f}"
                     f", a_new - s {fmt(row['scan_specific'])}, s / w {fmt(row['s_over_w'], False)}; P a_new "
                     f"{row['a_new']['P']:.3f}, s {row['s']['P']:.3f}; directions {dirs['0.9']['median']:.1f} / "
                     f"{dirs['0.5']['median']:.1f}")
    for x, d in deltas.items():
        lines.append(f"   {x} - CV: D_A {fmt(d['A'])}, D_s {fmt(d['s'])} (m_s {m['m_s']:.3f}), D_R {fmt(d['R'])}")
    for grp, rows in sc.get("split", {}).items():
        lines.append(f"   memorisation {grp} (stage 188's own-part drop, ADNI training subjects): " + "; ".join(
            f"seed {s} own {r['own']['train']:.3f} -> {r['own']['new']:.3f} (drop {r['own']['drop']:+.3f})"
            for s, r in rows.items()))
    for table, _ in C.TABLES:
        if table not in an:
            continue
        blk = an[table]
        lines.append(f"   M, {table} ({blk['readable']} readable; held-out): "
                     + ", ".join(f"{x} {blk['M'][x][C.RULE_SET]['point']:.4f}" for x in ARMS if x in blk["M"])
                     + "; " + ", ".join(f"Δ_{c} {fmt(blk['delta'][c][C.RULE_SET])}" for c in blk["delta"]))
    if finals:
        lines.append("   G's rebuilds (running statistics from the recomputed gauge, |mean shift| / SD per pooled "
                     "feature; median over rebuilds of each rebuild's median, and the last rebuild's median / p90):")
        for s in SEEDS:
            rb = finals.get(RUN_G.format(s), {}).get("rebuilds", {})
            if rb:
                last = rb[max(rb)]
                lines.append("      " + RUN_G.format(s) + ": " + ", ".join(
                    f"{v} {np.median([r[v]['median'] for r in rb.values()]):.3f} (last {last[v]['median']:.3f} / "
                    f"{last[v]['p90']:.3f})" for v in ("T1", "FLAIR")))
        lines.append("   log lines (top-1 among new / training subjects, stored gauge; held-out loss; training "
                     "InfoNCE):")
        for run, rec in sorted(finals.items()):
            r = rec.get(LAST, {})
            if "top1_new" in r:
                lines.append(f"      {run} step {LAST}: top-1 {r['top1_new']:.3f} / {r['top1_train']:.3f}, held-out "
                             f"{r['heldout']:.3f}, training {r.get('train', {}).get('global', float('nan')):.3f}")
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
        Path(summary_path).with_suffix(".json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("score")
    q.add_argument("out")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest"):
        q.add_argument(flag, required=True)
    q = sub.add_parser("rules")
    q.add_argument("score")
    q.add_argument("--finals")
    q.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.finals, a.summary)


if __name__ == "__main__":
    main()
