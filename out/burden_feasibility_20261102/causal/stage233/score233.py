"""Stage 233 (rules in causal/stage233/NOTES.md, written 16 Dec before this code or any run): does the number of
training subjects set the 2 mm 20-unit contrastive code's seed agreement? Stage 131's recipe on a fixed random half of
the training subjects (H) against stage 220's CV, read on the 431 new subjects with stage 219's split: rule N (a_new),
rule F (s), the step-10,000 reading (equal passes per subject, read one way only) and the described values. Stage
219's recon_check.py supplies the pair plans and statistics (unchanged copy); memorisation (stage 188's own-part drop)
and anatomy (stage 187's M) are read as stage 220's remedies220.py reads them.

  python score233.py score OUT --adni DIR --half ROWS --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV
  python score233.py rules SCORE --sim219 SIM --finals TXT [--summary TXT]

score runs on the cluster (CPU) with PYTHONPATH=<stage233>:<stage187>:out/burden_feasibility_20261102:
out/regional_pilot_20261028/shim:.; rules runs on the PC. Everything written is an aggregate over subjects.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

import batches as B
import memorisation as M
import recon_check as RC
import seed_stability as S

SEEDS = (42, 1, 2)
RUNS = {"H": "adni_n4_96_codebatch_predict1_c20_20k_j3_half_s{}",  # this stage: --train-rows half_rows.npy
        "CV": "adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s{}",  # stage 220: stage 131's recipe on V100s
        "C": "adni_n4_96_codebatch_predict1_c20_20k_j3_s{}"}  # stage 131 (A100)
ARMS = ("H", "CV", "C", "H10", "CV10")  # H10, CV10: the step-10,000 checkpoints
READOUT = "kernel"  # K'
MIN_SEEDS = 2  # gate T
HALF_N, HALF_OF = 560, 1121
HALF_SHA = "8ff525932d5d38727095101c18509e016bb883224bf24cd68fbb45cdc079eec3"  # half_rows.npy, drawn 16 Dec
GATE_G = {"a_new": 0.658262, "s": 0.565616}  # stage 219's score.json: C on the new subjects
GATE_TOL = 0.002
GATE_L = 0.5  # training InfoNCE (50-step average) at step 20,000 at most half its step-50 value
FLOOR = 0.03  # the margin's floor (stage 219's)
LAST, MIDDLE, FIRST = 20000, 10000, 50
LEVELS = (0.9, 0.5)  # stage 184's shared-direction counts
COMPARE = {  # name: (arm, reference, statistic)
    "N": ("H", "CV", "a_new"),  # rule N
    "F": ("H", "CV", "s"),  # rule F
    "N10": ("H10", "CV", "a_new"),  # equal passes per subject: read one way only
    "F10": ("H10", "CV", "s"),
    "N10_steps": ("H10", "CV10", "a_new"),  # equal steps, described
    "F10_steps": ("H10", "CV10", "s"),
    "GPU_a": ("C", "CV", "a_new"),  # stage 131's A100 codes against CV, described
    "GPU_s": ("C", "CV", "s"),
    "CV_late_a": ("CV", "CV10", "a_new"),  # CV from step 10,000 to 20,000, described
    "CV_late_s": ("CV", "CV10", "s"),
}
N_NAMES = {"less": "fewer subjects, less agreement", "level": "not the number of subjects",
           "more": "fewer subjects, more agreement", "described": "described"}
F_NAMES = {"less": "less shared content reproduced", "level": "shared content level",
           "more": "more shared content reproduced", "described": "described"}
ANATOMY_ARMS = ("CV", "H")
SEED_ANATOMY = 181  # stage 181's resamples, as stages 187 and 220


def paths(root):
    root = Path(root)
    out = {f"H_s{s}": root / "stage233" / "exports" / f"{RUNS['H'].format(s)}.npz" for s in SEEDS}
    out.update({f"CV_s{s}": root / "stage220" / "exports" / f"{RUNS['CV'].format(s)}.npz" for s in SEEDS})
    out.update({f"C_s{s}": root / "stage131" / "exports" / f"{RUNS['C'].format(s)}.npz" for s in SEEDS})
    out.update({f"H10_s{s}": root / "stage233" / "exports_10k" / f"{RUNS['H'].format(s)}_step10k.npz" for s in SEEDS})
    out.update({f"CV10_s{s}": root / "stage233" / "cv_exports_10k" / f"{RUNS['CV'].format(s)}_step10k.npz"
                for s in SEEDS})
    return out


def labels_of(codes, side):
    return [k for k in codes if S.side_of(k) == side]


def load_half(path):
    raw = Path(path).read_bytes()
    rows = np.load(path)
    return rows.astype(np.int64), hashlib.sha256(raw).hexdigest()


# --- the score (cluster) ----------------------------------------------------------------------------------------------


def directions(pairs, level, readout=READOUT):
    """Stage 184's count: per pair the directions of the target whose explained share is at least ``level`` (views
    averaged); median and range over the pairs."""
    vals = [float(np.mean([np.sum(np.asarray(rec[v][readout]["spectrum"]) >= level) for v in rec]))
            for rec in pairs.values()]
    return {"median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n": len(vals)}


def new_stats(pairs, boots, arms):
    """Per arm a_new, s, w, a_new - s, s / w and the shared-direction counts; every comparison in COMPARE whose arms
    are present, with intervals from the shared resamples of the new subjects."""
    sets = {x: RC.cross_sets(pairs, boots, x) for x in arms}
    out = {"arms": {}, "deltas": {}}
    for x, st in sets.items():
        if not st["s"][0] or not st["w"][0]:
            continue
        row = {k: RC.described(p) for k, (p, _) in st.items()}
        b_new, b_s, b_w = (RC.boot_median(st[k][1]) for k in ("a_new", "s", "w"))
        lo, hi = np.percentile(b_new - b_s, [2.5, 97.5])
        row["scan_specific"] = {"point": row["a_new"]["median"] - row["s"]["median"], "lo": float(lo), "hi": float(hi)}
        row["s_over_w"] = RC.ratio(row["s"]["median"], row["w"]["median"], b_s, b_w)
        row["directions"] = {str(level): directions(st["a_new"][0], level) for level in LEVELS}
        out["arms"][x] = row
    for name, (x, ref, stat) in COMPARE.items():
        if x in out["arms"] and ref in out["arms"]:
            out["deltas"][name] = S.compare(*sets[x][stat], *sets[ref][stat], readout=READOUT)
    return out


def memorised(codes, half, n_train):
    """Stage 188's measure for H (its own training subjects: the listed rows) and CV (all training subjects)."""
    out = {}
    for side, rows in (("H", half), ("CV", None)):
        group = {int(k.split("_s")[1]): codes[k] for k in labels_of(codes, side)}
        if len(group) < MIN_SEEDS:
            continue
        if rows is not None:
            group = {s: (np.ascontiguousarray(tr[:, rows]), new) for s, (tr, new) in group.items()}
        out[side] = M.measure(group, M.fold_labels(n_train if rows is None else len(rows)))
        for seed, r in out[side].items():
            print(M.seed_line(f"{side} seed {seed}", r), flush=True)
    return out


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def arm_stats(r2, boot, r2h, booth, readable):
    """remedies220.arm_stats with this stage's arms: M per arm over all subjects and the held-out subjects, and H's
    paired difference from CV."""
    import width as W

    out = {"readable": int(readable.sum()), "M": {}, "delta": {}}
    per = {}
    for x in ANATOMY_ARMS:
        labs = [f"{x}_s{s}" for s in SEEDS if f"{x}_s{s}" in r2]
        if not labs:
            continue
        per[x] = (W.per_measure(r2, boot, labs), W.per_measure(r2h, booth, labs))
        (p, s), (q, t) = per[x]
        out["M"][x] = {"seeds": len(labs), "all": summary(p[readable].mean(), s[:, readable].mean(1)),
                       "heldout": summary(q[readable].mean(), t[:, readable].mean(1))}
    if "H" in per and "CV" in per:
        blk = {}
        for i, part in enumerate(("all", "heldout")):
            d, ds = per["H"][i][0] - per["CV"][i][0], per["H"][i][1] - per["CV"][i][1]
            blk[part] = summary(d[readable].mean(), ds[:, readable].mean(1))
        out["delta"]["H-CV"] = blk
    return out


def anatomy(codes, a):
    """remedies220.anatomy (stage 187's readout, cross-fitted K' over the subjects with FreeSurfer anchors) for H and
    CV."""
    import adni_anchors as A
    import code_to_code as T
    import own_parts as O
    import retrain as RT
    import shared_measures as SM
    import width as W

    reps, ids = A.representations(codes, {}, [], a.bank2)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
    folds = T.fold_list(n)
    idx, idx_he = A.boot_indices(n, seed=SEED_ANATOMY), A.boot_indices(n - n_tr, seed=SEED_ANATOMY)
    out = {"subjects": {"train": n_tr, "heldout": n - n_tr}, "measures": len(names)}
    for k in (0, W.RULE_K):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        r2, boot, r2h, booth = RT.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
        part = "whole" if k == 0 else "own"
        out[part] = arm_stats(r2, boot, r2h, booth, readable)
        print(f"anatomy {part}: {out[part]['readable']} readable; M "
              f"{json.dumps({x: round(m['all']['point'], 4) for x, m in out[part]['M'].items()})}", flush=True)
    return out


def truthy(value):
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def shares(values):
    values = [v for v in values if v not in (None, "")]
    keys = sorted(set(values))
    return {"n": len(values), **{k: round(values.count(k) / len(values), 4) for k in keys}} if values else {"n": 0}


def mean_sd(values):
    v = np.asarray([float(x) for x in values if x not in (None, "")], dtype=np.float64)
    v = v[np.isfinite(v)]
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std())} if len(v) else {"n": 0}


def makeup(bank2, anchors, half, ids):
    """The half's make-up against the rest and all training subjects, as aggregates: diagnosis group (the bank's
    manifest), field strength, ADNI phase and ICV (stage 105's anchors, for the subjects that have them). The bank's
    train_ids.npy must list the exports' training subjects in their order, and the manifest's training rows must
    match it."""
    n_train = len(ids)
    if not np.array_equal(np.load(Path(bank2) / "train_ids.npy").astype(str), ids):
        return {"error": "the bank's train_ids.npy differs from the exports' training subjects; make-up not described"}
    group = {}
    with open(Path(bank2) / "manifest.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("split") == "train" and not truthy(r.get("excluded", "")) and r.get("row", "") != "":
                group[int(r["row"])] = (r["subject"], r.get("group", ""))
    if sorted(group) != list(range(n_train)) or any(group[i][0] != ids[i] for i in range(n_train)):
        return {"error": "the manifest's training rows do not match train_ids.npy; make-up not described"}
    anchor = {}
    with open(anchors, newline="") as f:
        for r in csv.DictReader(f):
            anchor[r["subject"]] = (r.get("field_strength", ""), r.get("phase", ""), r.get("icv", ""))
    sets = {"half": np.asarray(half), "rest": np.setdiff1d(np.arange(n_train), half), "all": np.arange(n_train)}
    out = {}
    for name, rows in sets.items():
        subj = [ids[i] for i in rows]
        out[name] = {"subjects": int(len(rows)),
                     "group": shares([group[i][1] for i in rows]),
                     "field_strength": shares([anchor[s][0] for s in subj if s in anchor]),
                     "phase": shares([anchor[s][1] for s in subj if s in anchor]),
                     "icv": mean_sd([anchor[s][2] for s in subj if s in anchor])}
    return out


def score(out, a):
    found = paths(a.adni)
    codes, missing, (n_train, n_new) = B.load(found)
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects", flush=True)
    half, digest = load_half(a.half)
    result = {"subjects": {"train": n_train, "new": n_new}, "missing": missing, "loaded": sorted(codes),
              "half": {"n": int(len(half)), "sha256": digest, "of": int(n_train),
                       "in_range": bool(len(half) and half.min() >= 0 and half.max() < n_train
                                        and np.all(np.diff(half) > 0))}}
    Path(out).write_text(json.dumps(result, indent=1))
    arms = [x for x in ARMS if len(labels_of(codes, x)) >= MIN_SEEDS]
    new = RC.with_swaps({k: np.ascontiguousarray(v[1]) for k, v in codes.items() if S.side_of(k) in arms})
    pairs, boots, _ = S.plan_pairs(new, RC.cross_plan([k for k in codes if S.side_of(k) in arms], arms),
                                   S.fold_list(n_new), S.counts_of(n_new), S.READOUTS, log=True)
    result["new"] = new_stats(pairs, boots, arms)
    result["pairs_new"] = S.flatten(pairs)
    Path(out).write_text(json.dumps(result, indent=1))
    print("new subjects: " + "; ".join(f"{k} {json.dumps(v)}" for k, v in result["new"]["deltas"].items()), flush=True)
    result["memorisation"] = memorised(codes, half, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    if a.anatomy:
        result["anatomy"] = anatomy({k: str(found[k]) for k in codes if S.side_of(k) in ANATOMY_ARMS}, a)
        Path(out).write_text(json.dumps(result, indent=1))
    try:
        with np.load(found[sorted(codes)[0]]) as d:
            ids_train = d["ids_train"].astype(str)
        result["makeup"] = makeup(a.bank2, a.anchors, half, ids_train)
    except (OSError, KeyError, ValueError) as e:  # described only: a failure here blocks nothing
        result["makeup"] = {"error": f"{type(e).__name__}: {e}"}
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) ---------------------------------------------------------------------------------------------------

TOP1 = re.compile(r"^step +(\d+) val top-1 ([0-9.]+) \(train ([0-9.]+)\).*held-out loss ([0-9.]+)")
TRAIN_LOSS = re.compile(r"^step +(\d+) ((?:[a-z_]+ [0-9.]+ )+)[0-9.]+s/step")
ROWS = re.compile(r"training rows: (\d+) of (\d+) from (\S+) \(sha256 ([0-9a-f]{64})\)")


def finals_of(text):
    """The job's finals.txt ("RUN: line") -> {run: {step: {...}, "rows": {...}}}."""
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
        elif m := ROWS.search(rest):
            rec["rows"] = {"n": int(m[1]), "of": int(m[2]), "file": m[3], "sha256": m[4]}
    return out


def verdict(d, m):
    """One rule's reading of a difference with its interval (NOTES.md rules N and F)."""
    if d["point"] <= -m and d["hi"] < 0:
        return "less"
    if abs(d["point"]) < m:
        return "level"
    if d["point"] >= m and d["lo"] > 0:
        return "more"
    return "described"


def reading(n, f):
    """Rules N and F read together (fixed before results)."""
    if n == "less" and f == "less":
        return "the number of subjects limits what the seeds share"
    if n == "less" and f == "level":
        return "fewer subjects add seed-specific parts outside the shared content"
    if n == "level" and f == "level":
        return "the number of subjects does not set agreement between 560 and 1,121 subjects"
    if "more" in (n, f):
        return "the account is wrong in direction"
    return "described as it comes"


def equal_passes(d, m):
    """The step-10,000 reading, one way only."""
    if d["point"] <= -m and d["hi"] < 0:
        return "fewer subjects lower agreement even at equal passes"
    return "described"


def gates(sc, finals):
    """G (the scorer), T (training), S (the half) and L (learning), with their details."""
    arms = sc.get("new", {}).get("arms", {})
    got = {k: arms.get("C", {}).get(k, {}).get("median") for k in GATE_G}
    g = all(v is not None and abs(v - GATE_G[k]) <= GATE_TOL for k, v in got.items())
    h_loaded = [k for k in sc["loaded"] if S.side_of(k) == "H"]
    cv_loaded = [k for k in sc["loaded"] if S.side_of(k) == "CV"]
    t = len(h_loaded) >= MIN_SEEDS and len(cv_loaded) >= MIN_SEEDS and "N" in sc.get("new", {}).get("deltas", {})
    s_detail, l_detail = {}, {}
    for label in h_loaded:
        run = RUNS["H"].format(label.split("_s")[1])
        rec = finals.get(run, {})
        rows = rec.get("rows", {})
        s_detail[label] = rows.get("n") == HALF_N and rows.get("of") == HALF_OF and rows.get("sha256") == HALF_SHA
        first = rec.get(FIRST, {}).get("train", {}).get("global")
        last = rec.get(LAST, {}).get("train", {}).get("global")
        l_detail[label] = {"first": first, "last": last,
                           "passes": first is not None and last is not None and last <= GATE_L * first}
    half = sc.get("half", {})
    s = (bool(s_detail) and all(s_detail.values()) and half.get("sha256") == HALF_SHA and half.get("n") == HALF_N
         and half.get("of") == HALF_OF and half.get("in_range", False))
    lg = bool(l_detail) and all(r["passes"] for r in l_detail.values())
    return {"G": g, "G_values": got, "T": t, "S": s, "S_detail": s_detail, "L": lg, "L_detail": l_detail}


def fmt(d):
    return f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if "lo" in d else f"{d['point']:+.3f}"


def rules(score_path, sim219_path, finals_path, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    sim = json.loads(Path(sim219_path).read_text())
    m = max(FLOOR, sim["margin"]["q95_abs_delta_new"], sim["margin"]["q95_abs_delta_s"])
    finals = finals_of(Path(finals_path).read_text()) if finals_path and Path(finals_path).exists() else {}
    g = gates(sc, finals)
    out = {"margin": m, "gates": g}
    lines = ["Stage 233: does the number of training subjects set the 2 mm 20-unit contrastive code's seed agreement? "
             "(rules in causal/stage233/NOTES.md)",
             f"subjects {sc['subjects']}; loaded {len(sc['loaded'])}; missing {sc['missing'] or 'none'}",
             f"margin m {m:.3f} (stage 219's null at 431 subjects, three seeds, 20 units: 95th percentiles |delta "
             f"a_new| {sim['margin']['q95_abs_delta_new']:.3f}, |delta s| {sim['margin']['q95_abs_delta_s']:.3f}; "
             f"floor {FLOOR})",
             f"gate G (C's a_new and s against stage 219's, within {GATE_TOL}): {'passes' if g['G'] else 'FAILS'} "
             f"({json.dumps(g['G_values'])} against {json.dumps(GATE_G)})",
             f"gate T (at least {MIN_SEEDS} H and CV seeds exported, same subjects): {'passes' if g['T'] else 'FAILS'}",
             f"gate S (each H log names {HALF_N} of {HALF_OF} rows and sha256 {HALF_SHA[:12]}; the scorer's list "
             f"the same): {'passes' if g['S'] else 'FAILS'} ({json.dumps(g['S_detail'])})",
             "gate L (training InfoNCE at step 20,000 at most half its step-50 value): "
             + ("passes" if g["L"] else "FAILS") + " ("
             + ", ".join(f"{k} {r['first']} -> {r['last']}" for k, r in g["L_detail"].items()) + ")"]
    ok = all(g[k] for k in ("G", "T", "S", "L"))
    out["gates_pass"] = ok
    new = sc.get("new", {})
    deltas, arms = new.get("deltas", {}), new.get("arms", {})
    if ok:
        n, f = verdict(deltas["N"], m), verdict(deltas["F"], m)
        out.update({"N": N_NAMES[n], "F": F_NAMES[f], "reading": reading(n, f)})
        lines += ["",
                  f"RULE N: {N_NAMES[n].upper()} (D_N = a_new(H) - a_new(CV) = {fmt(deltas['N'])}; H "
                  f"{arms['H']['a_new']['median']:.3f}, CV {arms['CV']['a_new']['median']:.3f})",
                  f"RULE F: {F_NAMES[f].upper()} (D_F = s(H) - s(CV) = {fmt(deltas['F'])}; H "
                  f"{arms['H']['s']['median']:.3f}, CV {arms['CV']['s']['median']:.3f})",
                  f"READING: {reading(n, f)}"]
        if "N10" in deltas:
            e = equal_passes(deltas["N10"], m)
            out["equal_passes"] = e
            lines.append(f"STEP 10,000 (equal passes, read one way only): {e} (a_new(H at 10,000) - a_new(CV at "
                         f"20,000) = {fmt(deltas['N10'])})")
        else:
            lines.append("STEP 10,000: H's step-10,000 exports missing; not read")
    else:
        lines += ["", "A GATE FAILS: nothing is read."]
    lines += ["", "described (new subjects; a_new same view, s across views and seeds, w across views within a seed, "
                  "a_new - s scan-specific, s / w the share of a seed's T1-FLAIR-shared content another seed "
                  "reproduces; directions another seed predicts at R2 >= .9 / >= .5):"]
    for x, row in arms.items():
        dirs = row["directions"]
        lines.append(f"   {x}: a_new {row['a_new']['median']:.3f}, s {row['s']['median']:.3f}, w "
                     f"{row['w']['median']:.3f}, a_new - s {fmt(row['scan_specific'])}, s / w {fmt(row['s_over_w'])}; "
                     f"P a_new {row['a_new']['P']:.3f}, s {row['s']['P']:.3f}; directions "
                     f"{dirs['0.9']['median']:.1f} / {dirs['0.5']['median']:.1f}")
    for name in ("F10", "N10_steps", "F10_steps", "GPU_a", "GPU_s", "CV_late_a", "CV_late_s"):
        if name in deltas:
            x, ref, stat = COMPARE[name]
            lines.append(f"   {name}: {stat}({x}) - {stat}({ref}) = {fmt(deltas[name])}")
    mem = sc.get("memorisation", {})
    if mem:
        lines.append("described (stage 188's own-part drop; H on its 560 training subjects, CV on 1,121):")
        for side, rows in mem.items():
            for seed, r in rows.items():
                lines.append("   " + M.seed_line(f"{side} seed {seed}", r))
    an = sc.get("anatomy", {})
    for part in ("whole", "own"):
        if part in an:
            blk = an[part]
            arms_m = ", ".join(f"{x} {fmt(v['all'])}" for x, v in blk["M"].items())
            delta = blk["delta"].get("H-CV", {})
            lines.append(f"described (stage 187's M, {part}; {blk['readable']} readable): {arms_m}; H - CV all "
                         f"{fmt(delta['all']) if delta else 'n/a'}, held-out {fmt(delta['heldout']) if delta else 'n/a'}")
    mk = sc.get("makeup", {})
    if mk:
        lines.append("described (the half's make-up): " + json.dumps(mk))
    if finals:
        lines.append("described (step-20,000 log lines: top-1 among new / training subjects, held-out loss, training "
                     "InfoNCE):")
        for run, rec in sorted(finals.items()):
            r = rec.get(LAST, {})
            if "top1_new" in r:
                lines.append(f"   {run}: top-1 {r['top1_new']:.3f} / {r['top1_train']:.3f}, held-out {r['heldout']:.3f}"
                             f", training {r.get('train', {}).get('global', float('nan')):.3f}")
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
        Path(summary_path).with_suffix(".json").write_text(json.dumps(out, indent=1))
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("score")
    q.add_argument("out")
    q.add_argument("--adni", required=True)
    q.add_argument("--half", required=True)
    q.add_argument("--bank2", required=True)
    q.add_argument("--anchors", required=True)
    q.add_argument("--freesurfer", required=True)
    q.add_argument("--manifest", required=True)
    q.add_argument("--no-anatomy", dest="anatomy", action="store_false")
    q = sub.add_parser("rules")
    q.add_argument("score")
    q.add_argument("--sim219", required=True)
    q.add_argument("--finals")
    q.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.sim219, a.finals, a.summary)


if __name__ == "__main__":
    main()
