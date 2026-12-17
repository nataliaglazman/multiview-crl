"""Stage 246 (rules in causal/stage246/NOTES.md, written 17 Dec 2026 before this code or any result, with corrections 1
to 3): does training on about 2.5 times as many people (arm B: ADNI's 1,121 training people plus the AMIGO extra bank)
make the 2 mm 20-unit contrastive seeds agree more on ADNI's new subjects (rule A) and read more FreeSurfer anatomy
(rule M)? What they keep in common (s / w, D_R) is described only (correction 3). Stage 240's rule J on B's three seeds, the gates (G, P, E, T,
L), the step-50,000 reading (one way) and the described values. Agreement goes through core246's statistics (the
simulation's) on the 431 new subjects, anatomy through core240.anatomy on the 272 held-out subjects.

  python score246.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV --extra DIR
  python score246.py rules SCORE --gates JSON [--counts JSON] [--finals TXT] [--summary TXT]

score runs on the cluster (CPU) with PYTHONPATH=<stage246>:<stage187>:<stage90>:out/burden_feasibility_20261102:
out/regional_pilot_20261028/shim:.; rules on the cluster or the PC. Everything written is an aggregate over subjects.
"""

import argparse
import csv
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
RUN_B = P1 + "_c20_50k_j3_amigo_s{}"  # job_train246.sh's runs
RUN_CV = P1 + "_c20_20k_j3_v100_s{}"
RUNS = {"B": "stage246/exports_20k/" + RUN_B + "_step20k.npz",  # the rules: step 20,000
        "B50": "stage246/exports/" + RUN_B + ".npz",  # step 50,000: described, read one way
        "CV": "stage220/exports/" + RUN_CV + ".npz",  # the reference
        "C": "stage131/exports/" + P1 + "_c20_20k_j3_s{}.npz",  # gate G; described
        "H": "stage233/exports/" + P1 + "_c20_20k_j3_half_s{}.npz"}  # described
ARMS = tuple(RUNS)
REF = "CV"
MIN_SEEDS = 2  # gate T
SPLIT = ("B", "CV")  # stage 188's split: B's for rules K and J, both for memorisation (described)
CONTRASTS = {"M": ("B", "CV"), "M50": ("B50", "CV"), "M_H": ("H", "CV"), "M_C": ("C", "CV"),
             "K": ("B_S", "B"), "J": ("B_J", "B"), "J20": ("B_J20", "B"), "J_vs_J20": ("B_J", "B_J20")}
GATE_G = {"a_new": 0.658262, "s": 0.565616}  # stage 219's score.json: C on the new subjects
GATE_G_M = {"whole": 0.186154, "own": 0.093520}  # stage 240's G1 (stage 205's): C's M on the held-out subjects
GATE_TOL = 0.002
GATE_L = 0.5  # training InfoNCE (50-step average) at step 20,000 at most half its step-50 value
FIRST, MIDDLE, LAST = 50, 20000, 50000
MAIN_ROWS = 1121
ORDER_SEED = 246
# Gate E's pair, recorded in NOTES.md after the bank step and before submission (a test checks them against NOTES).
GATE_E = {"rows": 1565, "sha256": "6e02663d2a6286577d10883c8053316e8f1197414d304dcba6652208c975cf5d"}
# sim246.py's margins (sim/margins.json "margins"), recorded in NOTES.md before this scorer runs (a test checks them);
# m_R for scale only (correction 3)
MARGINS = {"m_A": 0.06852032008849428, "m_s": 0.06727387344903091, "m_R": 0.08574359113631823, "m_M_whole": 0.01,
           "m_M_own": 0.01}
J_MARGINS = {"m_K": 0.01, "m_J": 0.01, "m_J20": 0.01}  # stage 240's, both tables
LEVELS = (0.9, 0.5)  # stage 184's shared-direction counts
ADNI_FOLDERS = ("ADNI_MRI", "ADNI2_Baseline", "ADNI3")  # the extra rows' ADNI folders: one source, ADNI's scanners
SOURCES = ("ADNI", "SABRE", "EPAD", "PREVENTAD", "POPPY")
READ_FOLDS, PERMUTATIONS, SEED_READ = 5, 20, 246
A_NAMES = {"more": "more people, more agreement", "level": "level", "less": "more people, less agreement",
           "described": "described"}
READING_A = {  # correction 3: the reading follows rule A alone
    "more": "more people raise agreement on ADNI's new subjects (whether the share each seed holds alone moves with "
    "them is described: D_R)",
    "level": K.READINGS["none"], "less": K.READINGS["none"], "described": "described"}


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
    if "B_J" in present:
        groups.update({"B_S": [f"B_S_s{s}" for s in SEEDS], "B_O": [f"B_O_s{s}" for s in SEEDS], "B_J": ["B_J"],
                       "B_J20": ["B_J20"]})
    groups["image"] = ["image"]
    contrasts = {k: v for k, v in CONTRASTS.items() if v[0] in groups and v[1] in groups}
    return groups, contrasts


def sources_of(extra):
    """The source of each kept row of the extra bank, in row order (its manifest's folder; ADNI's folders are one)."""
    with open(Path(extra) / "bank" / "manifest.csv", newline="") as f:
        kept = sorted((int(r["row"]), r["folder"]) for r in csv.DictReader(f) if int(r["row"]) >= 0)
    if [r for r, _ in kept] != list(range(len(kept))):
        raise SystemExit(f"{extra}/bank/manifest.csv: the kept rows are not 0..{len(kept) - 1}")
    out = ["ADNI" if f in ADNI_FOLDERS else f for _, f in kept]
    unknown = sorted(set(out) - set(SOURCES))
    if unknown:
        raise SystemExit(f"unknown sources in the extra bank: {unknown}")
    return out


def readability(x, y, seed=SEED_READ, permutations=PERMUTATIONS, folds=READ_FOLDS, jobs=5):
    """Balanced accuracy of a cross-validated RBF support-vector classifier (standardized inputs, balanced class
    weights, stratified folds) reading y from x, with a label-permutation null."""
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)

    def score(labels):
        return float(balanced_accuracy_score(labels, cross_val_predict(model, x, labels, cv=cv, n_jobs=jobs)))

    rng = np.random.default_rng(seed)
    null = np.array([score(rng.permutation(y)) for _ in range(permutations)])
    return {"balanced_accuracy": score(y), "null_mean": float(null.mean()), "null_q95": float(np.percentile(null, 95)),
            "chance": 1 / len(set(y)), "permutations": permutations}


def cohorts(root, extra, codes, log=print, **kw):
    """Described: each source's readability (the five sources: ADNI, its training rows and the extra ADNI people,
    and the four cohorts) from B's codes at step 20,000 and from CV's, per view and seed (export246.py
    --extra-codes; CV never trained on the extra rows). Also each file's training codes against the arm's export."""
    sources = sources_of(extra)
    out = {"rows": {}, "arms": {}}
    for arm, run in (("B", RUN_B + "_step20k"), ("CV", RUN_CV)):
        per = {}
        for s in SEEDS:
            path = Path(root) / "stage246" / "extra_codes" / f"{run.format(s)}.npz"
            if not path.exists():
                continue
            with np.load(path) as d:
                meta = json.loads(str(d["meta"]))
                tr = np.asarray(d["code_adni_train"], dtype=np.float64)
                ex = np.asarray(d["code_extra"], dtype=np.float64)
            if ex.shape[1] != len(sources):
                raise SystemExit(f"{path.name}: {ex.shape[1]} extra codes for {len(sources)} kept extra rows")
            y = np.array(["ADNI"] * tr.shape[1] + sources)
            out["rows"] = {k: int(np.sum(y == k)) for k in SOURCES}
            rec = {"gauge_rows": meta["gauge_rows"], "step": meta["step"], "extra_sha256": meta["extra_sha256"]}
            if f"{arm}_s{s}" in codes:
                rec["training_codes_vs_export"] = float(np.abs(codes[f"{arm}_s{s}"][0] - tr).max())
            for v, view in enumerate(("T1", "FLAIR")):
                rec[view] = readability(np.vstack([tr[v], ex[v]]), y, **kw)
            per[str(s)] = rec
            log(f"cohorts {arm} seed {s}: balanced accuracy T1 {rec['T1']['balanced_accuracy']:.3f}, FLAIR "
                f"{rec['FLAIR']['balanced_accuracy']:.3f} (null mean {rec['T1']['null_mean']:.3f})")
        if per:
            out["arms"][arm] = {"seeds": per, "mean": {view: float(np.mean([r[view]["balanced_accuracy"]
                                                                              for r in per.values()]))
                                                       for view in ("T1", "FLAIR")}}
    return out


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
            if g == "B":
                reps.update(C.derived(parts, prefix="B_"))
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
    save()
    if a.extra:
        try:
            result["cohorts"] = cohorts(a.adni, a.extra, codes, log=log)
        except (OSError, KeyError, ValueError) as e:  # described only: a failure here blocks nothing
            result["cohorts"] = {"error": f"{type(e).__name__}: {e}"}
        save()
    result["modules"] = study_modules()
    result["seconds"] = round(time.time() - t0)
    save()
    log(f"SCORE {out}")


# --- the rules (cluster or PC) ----------------------------------------------------------------------------------------

TOP1 = re.compile(r"^step +(\d+) val top-1 ([0-9.]+) \(train ([0-9.]+)\).*held-out loss ([0-9.]+)")
TRAIN_LOSS = re.compile(r"^step +(\d+) ((?:[a-z_]+ [0-9.]+ )+)[0-9.]+s/step")
EXTRA = re.compile(r"^extra bank: (\d+) rows from (\S+) \(sha256 ([0-9a-f]{64})\); training set (\d+) \+ (\d+) = "
                   r"(\d+) rows, order seed (\d+)$")


def finals_of(text):
    """The job's finals.txt ("RUN: line") -> {run: {step: {...}, "extra": {...}}}."""
    out = {}
    for line in text.splitlines():
        if ": " not in line:
            continue
        run, rest = line.split(": ", 1)
        rec = out.setdefault(run, {})
        if m := TOP1.match(rest):
            rec.setdefault(int(m[1]), {}).update(top1_new=float(m[2]), top1_train=float(m[3]), heldout=float(m[4]))
        elif m := TRAIN_LOSS.match(rest):
            words = m[2].split()
            rec.setdefault(int(m[1]), {})["train"] = {words[i]: float(words[i + 1]) for i in range(0, len(words), 2)}
        elif m := EXTRA.match(rest):
            rec["extra"] = {"rows": int(m[1]), "dir": m[2], "sha256": m[3], "main": int(m[4]), "total": int(m[6]),
                            "order_seed": int(m[7])}
    return out


def gates(sc, gate_file, finals, gate_e=None):
    """G (the scorers), P (the route), E (the extra rows), T (training) and L (learning), with their details."""
    gate_e = GATE_E if gate_e is None else gate_e
    arms = sc.get("new", {}).get("arms", {})
    an = sc.get("anatomy", {})
    g_values = {k: arms.get("C", {}).get(k, {}).get("median") for k in GATE_G}
    g_values.update({f"M_{t}": an.get(t, {}).get("M", {}).get("C", {}).get(C.RULE_SET, {}).get("point")
                     for t in GATE_G_M})
    want = {**GATE_G, **{f"M_{t}": v for t, v in GATE_G_M.items()}}
    g = all(g_values[k] is not None and abs(g_values[k] - v) <= GATE_TOL for k, v in want.items())
    p = bool(gate_file.get("P", {}).get("pass"))
    e_file = gate_file.get("E", {})
    loaded_b = [k for k in sc.get("loaded", []) if S.side_of(k) == "B"]
    e_detail = {}
    for label in loaded_b:
        rec = finals.get(RUN_B.format(label.split("_s")[1]), {}).get("extra", {})
        e_detail[label] = (gate_e["rows"] is not None and rec.get("rows") == gate_e["rows"]
                           and rec.get("sha256") == gate_e["sha256"] and rec.get("main") == MAIN_ROWS
                           and rec.get("total") == MAIN_ROWS + gate_e["rows"] and rec.get("order_seed") == ORDER_SEED)
    e = (bool(e_file.get("pass")) and gate_e["rows"] is not None and e_file.get("rows") == gate_e["rows"]
         and e_file.get("sha256") == gate_e["sha256"] and bool(e_detail) and all(e_detail.values()))
    loaded_cv = [k for k in sc.get("loaded", []) if S.side_of(k) == "CV"]
    t = len(loaded_b) >= MIN_SEEDS and len(loaded_cv) >= MIN_SEEDS and "B" in sc.get("new", {}).get("deltas", {})
    l_detail = {}
    for label in loaded_b:
        rec = finals.get(RUN_B.format(label.split("_s")[1]), {})
        first = rec.get(FIRST, {}).get("train", {}).get("global")
        last = rec.get(MIDDLE, {}).get("train", {}).get("global")
        l_detail[label] = {"first": first, "last": last,
                           "passes": first is not None and last is not None and last <= GATE_L * first}
    lg = bool(l_detail) and all(r["passes"] for r in l_detail.values())
    return {"G": g, "G_values": g_values, "P": p, "P_detail": gate_file.get("P", {}), "E": e, "E_detail": e_detail,
            "T": t, "L": lg, "L_detail": l_detail}


def joined_verdicts(an_table):
    """Stage 240's verdicts() for B on one table: gate S_J, rule K (described) and rule J with its J20 fallback."""
    sj = C.gate_sj({"J": an_table["M"]["B_J"], "J20": an_table["M"]["B_J20"]})
    k = C.verdict_k(an_table["delta"]["K"][C.RULE_SET], J_MARGINS["m_K"])
    name = "J" if sj else "J20"
    j = C.verdict_j(an_table["delta"][name][C.RULE_SET], J_MARGINS["m_J"] if sj else J_MARGINS["m_J20"])
    return {"S_J": sj, "K": k, "J": j, "J read with": name}


def equal_passes(b50, b20):
    """The step-50,000 reading, one way only."""
    if b50 == "more" and b20 == "level":
        return "more people raise agreement at equal passes"
    return "described"


def fmt(d, signed=True):
    f = "{:+.3f}" if signed else "{:.3f}"
    return (f.format(d["point"]) + (f" [{f.format(d['lo'])}, {f.format(d['hi'])}]" if "lo" in d else "")) if d else "n/a"


def rules(score_path, gates_path, counts_path=None, finals_path=None, summary_path=None, margins=None, gate_e=None):
    m = MARGINS if margins is None else margins
    if m is None:
        raise SystemExit("the margins are not recorded (sim246.py's margins.json, then MARGINS here)")
    sc = json.loads(Path(score_path).read_text())
    gate_file = json.loads(Path(gates_path).read_text())
    finals = finals_of(Path(finals_path).read_text()) if finals_path and Path(finals_path).exists() else {}
    g = gates(sc, gate_file, finals, gate_e)
    new = sc.get("new", {})
    deltas, arms, an = new.get("deltas", {}), new.get("arms", {}), sc.get("anatomy", {})
    out = {"margins": m, "gates": g}
    lines = ["Stage 246: do about 2.5 times as many people (arm B) make the 2 mm 20-unit contrastive seeds agree more, "
             "keep more of what they carry in common and read more anatomy? (rules in causal/stage246/NOTES.md)",
             f"subjects {sc['subjects']}; loaded {len(sc['loaded'])}; missing {sc['missing'] or 'none'}",
             "margins (sim246.py's null): " + ", ".join(f"{k} {v:.3f}" for k, v in m.items())
             + f" (m_s and m_R for scale); rule J stage 240's ({J_MARGINS['m_J']:.2f})",
             f"gate G (C's a_new, s and M against stages 219 and 240, within {GATE_TOL}): "
             f"{'passes' if g['G'] else 'FAILS'} ({json.dumps(g['G_values'])})",
             f"gate P (the route): {'passes' if g['P'] else 'FAILS'} ({json.dumps(g['P_detail'])})",
             f"gate E (each B log names the extra bank recorded before submission: {GATE_E if gate_e is None else gate_e}"
             f"): {'passes' if g['E'] else 'FAILS'} ({json.dumps(g['E_detail'])})",
             f"gate T (at least {MIN_SEEDS} B and CV seeds exported, same subjects): {'passes' if g['T'] else 'FAILS'}",
             "gate L (training InfoNCE at step 20,000 at most half its step-50 value): "
             + ("passes" if g["L"] else "FAILS") + " ("
             + ", ".join(f"{k} {r['first']} -> {r['last']}" for k, r in g["L_detail"].items()) + ")"]
    ok = all(g[k] for k in ("G", "P", "E", "T", "L"))
    out["gates_pass"] = ok
    if ok:
        a = K.verdict(deltas["B"]["A"], m["m_A"], "A")
        out.update({"A": a, "reading": READING_A[a]})
        lines += ["",
                  f"RULE A: {A_NAMES[a].upper()} (D_A = a_new(B) - a_new(CV) = {fmt(deltas['B']['A'])}; B "
                  f"{arms['B']['a_new']['median']:.3f}, CV {arms['CV']['a_new']['median']:.3f})",
                  f"R, described only (correction 3): D_R = s/w(B) - s/w(CV) = {fmt(deltas['B']['R'])}; B "
                  f"{arms['B']['s_over_w']['point']:.3f}, CV {arms['CV']['s_over_w']['point']:.3f} (m_R "
                  f"{m['m_R']:.3f} for scale)",
                  f"READING: {READING_A[a]}"]
        out["M"], out["J"] = {}, {}
        for table, _ in C.TABLES:
            if table not in an or "M" not in an[table]["delta"]:
                lines.append(f"RULE M ({table}): not read (no anatomy)")
                continue
            d = an[table]["delta"]["M"][C.RULE_SET]
            v = K.verdict(d, m[f"m_M_{table}"], "M")
            out["M"][table] = v
            lines.append(f"RULE M ({'whole table' if table == 'whole' else 'own parts'}): {v.upper()} (D_M = M(B) - "
                         f"M(CV) = {fmt(d)}; B {an[table]['M']['B'][C.RULE_SET]['point']:.4f}, CV "
                         f"{an[table]['M']['CV'][C.RULE_SET]['point']:.4f})")
            if "B_J" in an[table]["M"]:
                jv = joined_verdicts(an[table])
                out["J"][table] = jv
                lines.append(f"RULE J ({table}): {jv['J'].upper()} (gate S_J {'passes' if jv['S_J'] else 'fails'}: "
                             f"read with {jv['J read with']}; Δ = {fmt(an[table]['delta'][jv['J read with']][C.RULE_SET])})")
            else:
                lines.append(f"RULE J ({table}): not read (B's three seeds were not all split)")
        if "B50" in deltas:
            e = equal_passes(K.verdict(deltas["B50"]["A"], m["m_A"], "A"), a)
            out["equal_passes"] = e
            lines.append(f"STEP 50,000 (about CV's passes per person, read one way only): {e} (a_new(B at 50,000) - "
                         f"a_new(CV) = {fmt(deltas['B50']['A'])})")
        else:
            lines.append("STEP 50,000: B's step-50,000 exports missing; not read")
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
    co = sc.get("cohorts", {})
    if "arms" in co:
        lines.append(f"   cohort readability (balanced accuracy over {len(SOURCES)} sources, rows {co['rows']}): "
                     + "; ".join(f"{x} T1 {v['mean']['T1']:.3f}, FLAIR {v['mean']['FLAIR']:.3f}"
                                 for x, v in co["arms"].items())
                     + " (chance .200; null means per seed in score.json)")
    elif co:
        lines.append(f"   cohort readability: {co}")
    if counts_path and Path(counts_path).exists():
        counts = json.loads(Path(counts_path).read_text())
        lines.append("   the people added after QC: " + json.dumps(counts.get("extra", {}).get("per_folder", {})))
    if finals:
        lines.append("   log lines (top-1 among new / training subjects, held-out loss, training InfoNCE):")
        for run, rec in sorted(finals.items()):
            for step in (MIDDLE, LAST):
                r = rec.get(step, {})
                if "top1_new" in r:
                    lines.append(f"      {run} step {step}: top-1 {r['top1_new']:.3f} / {r['top1_train']:.3f}, held-out "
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
    q.add_argument("--extra", help="the extra bank's folder (adni/stage246/extra): the cohort readability")
    q = sub.add_parser("rules")
    q.add_argument("score")
    q.add_argument("--gates", required=True)
    q.add_argument("--counts")
    q.add_argument("--finals")
    q.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.gates, a.counts, a.finals, a.summary)


if __name__ == "__main__":
    main()
