"""Stage 280 (rules in causal/stage280/NOTES.md, written 20 Dec before this code or any export): do scan only, G's
coarser grid and early stopping together stop E512 memorising? Stage 274's arm G (stage 267's R, the scan alone, with a
2 x 2 x 2 average to 3^3 before the linear map), its checkpoints every 2,000 steps, the stopping point by stage 267's
rule (the lowest validation loss, the earlier on a tie). No training.

  python score280.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster, CPU
  python score280.py rules SCORE --finals TXT [--curves DIR] [--summary TXT] [--json JSON]            # PC

The measures are stage 267's, unchanged (stage 260 part S's memorisation and agreement, stage 251's anatomy):
  - memorisation: stage 188's measure (stage 222's memorisation.py ae0cecd5ed06) on each 512-unit code's top 20 principal
    components fitted on the training people (seeds260.reduced_codes);
  - seed agreement: stage 184's top-20 a (stage 222's seed_stability.py daf32adad324) as part S read it;
  - anatomy: stage 187's FreeSurfer readout through stage 251's anatomy() calls; held-out M.
G_stop is read three times: against E512 (the three levers together), against stage 272's R_stop (the grid added to
scan only with early stopping) and against G20, its own step 20,000 (early stopping added to scan only with the grid).
Stage 272's score272.py, adapted.

Run with PYTHONPATH=<stage260>:<stage222>:<stage251>:<stage187>[:<stage90>]:<stage root>:<stage280>:<shim>:.
Everything written is an aggregate over people.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
REF = "E512"
G_RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_grid3_s{}"
R_RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{}"
E512_RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{}"
CKPT_STEPS = tuple(range(2000, 20001, 2000))
GSIDE = {t: f"G{t // 1000}k" for t in CKPT_STEPS}  # checkpoint step -> side
TRAJ = tuple(GSIDE[t] for t in CKPT_STEPS)
G20, G10 = GSIDE[20000], GSIDE[10000]
GSTOP = "Gstop"  # each G seed's code at its stopping point
RSTOP = "Rstop"  # stage 272's R_stop: each R seed's code at stage 272's stopping point
R272_STOPS = {42: 8000, 1: 16000, 2: 8000}  # stage 272's stopping points (its score.json)
READINGS = {"1": REF, "2": RSTOP, "3": G20}  # reading -> its reference
NAMES = {"1": "the three levers together", "2": "the grid added to the other two",
         "3": "early stopping added to scan only with the grid"}
SUBJECT = {"1": "scan only with the coarser grid and early stopping",
           "2": "the coarser grid on scan only with early stopping",
           "3": "early stopping on scan only with the coarser grid"}
CODES = {  # side -> export, relative to the cluster checkout's adni/ folder
    "E512": f"stage251/exports/{E512_RUN}.npz",
    **{GSIDE[t]: f"stage280/exports_ckpt/{G_RUN}_step{t // 1000}k.npz" for t in CKPT_STEPS},
    "ae512": "stage175/ae96_u512_s{}/trained.npz",  # gate A
}
STAGE274 = {G20: f"stage274/exports/{G_RUN}.npz", G10: f"stage274/exports_10k/{G_RUN}_step10k.npz"}  # described
CURVE = "stage280/curves/G_s{}.json"
MEMORISED = ("E512", GSTOP, RSTOP, "ae512") + TRAJ
TEST_ONLY = ("E512", GSTOP, G20)  # described: drops with the 156 test people alone as the new people
AGREEING = ("E512", GSTOP, RSTOP) + TRAJ  # the within-side top-20 a
CROSS = (("E512", GSTOP), (GSTOP, "E512"))  # described
RULE_PAIRS = ((GSTOP, REF), (GSTOP, RSTOP), (GSTOP, G20))  # (side, reference) of rules A and S
CELLS = RULE_PAIRS + ((G20, REF), (RSTOP, REF)) + tuple((s, G20) for s in TRAJ if s != G20)  # D = a(first) - a(second)
ANATOMY = ("E512", GSTOP, RSTOP) + TRAJ
DIFFS = CELLS
TABLES = ("whole", "own")
REDUCED = 20
D_STAR = 0.027  # stage 188's family-wise null drop
MARGIN_B = 0.08  # stage 188's simulation, as stages 189, 201, 205, 266 and 267 used it
MARGIN_S = 0.03  # stage 184's null at n = 1,552 with three seeds per side
COST, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # stage 187's margins
TOL = 0.002
GATE_RM = {42: 0.466824, 1: 0.489592, 2: 0.439119}  # stage 260 S: E512's own-part drops
GATE_RS = 0.917144  # stage 260 S: E512's median top-20 a
GATE_RA = {"whole": 0.227639, "own": 0.187444}  # stage 251: E512's held-out M
GATE_RG_DROPS = {G20: {42: 0.212754, 1: 0.231084, 2: 0.223076},  # stage 274: G's own-part drops
                 G10: {42: 0.118569, 1: 0.107559, 2: 0.121629}}  # and G_10k's
GATE_RG_M = {"whole": 0.277074, "own": 0.233097}  # stage 274: G's held-out M
GATE_RG_A = 0.966794  # stage 274: G's median top-20 a
GATE_R272_DROPS = {42: 0.179809, 1: 0.234971, 2: 0.113000}  # stage 272: R_stop's own-part drops
GATE_R272_M = {"whole": 0.280704, "own": 0.232381}  # stage 272: R_stop's held-out M
GATE_R272_A = 0.968716  # stage 272: R_stop's median top-20 a
MIN_SEEDS = 2
LAST = 20000
ROUNDED = 5e-4  # the log prints the held-out loss to three decimals
R_TRAJ_272 = ("stage 272's R trajectory (median drop; not scored again): 2,000 .047, 4,000 .076, 6,000 .093, 8,000 "
              ".136, 10,000 .123, 12,000 .106, 14,000 .213, 16,000 .198, 18,000 .305, 20,000 .305; held-out M .262 / "
              ".203 at 2,000 steps, .282 / .234 at 8,000, .276 / .231 at 20,000")


def seed_of(label):
    return int(label.rsplit("_s", 1)[1])


def side_of(label):
    return label.rsplit("_s", 1)[0]


def labels_of(labels, side):
    return [k for k in labels if side_of(k) == side]


# --- the stopping rule (stage 267's) ---------------------------------------------------------------------------------


def complete(curve):
    """A validation curve holds every evaluation, 0 to 20,000 every 2,000 steps, each finite."""
    return sorted(r["step"] for r in curve) == [0, *CKPT_STEPS] and all(np.isfinite(r["heldout_loss"]) for r in curve)


def stopping_point(curve):
    """The rule (NOTES.md): among checkpoints 2,000 to 20,000, the lowest held-out loss, the earlier on a tie."""
    rows = [(float(r["heldout_loss"]), int(r["step"])) for r in curve if r["step"] in CKPT_STEPS]
    return min(rows)[1] if rows else None


def curves_of(root):
    out = {}
    for s in SEEDS:
        p = Path(root) / CURVE.format(s)
        if p.exists():
            out[s] = json.loads(p.read_text())["curve"]
    return out


def stops_of(curves):
    return {s: stopping_point(c) for s, c in curves.items() if complete(c)}


def rstop_path(root, s):
    """Stage 272's export of R seed s at stage 272's stopping point."""
    return Path(root) / f"stage272/exports_ckpt/{R_RUN.format(s)}_step{R272_STOPS[s] // 1000}k.npz"


def paths(root, stops):
    """label -> export path for every side and seed, Rstop_sS -> stage 272's R_stop export, and Gstop_sS -> its
    stopping point's checkpoint export."""
    root = Path(root)
    out = {f"{side}_s{s}": root / CODES[side].format(s) for side in CODES for s in SEEDS}
    for s in SEEDS:
        out[f"{RSTOP}_s{s}"] = rstop_path(root, s)
    for s, step in stops.items():
        out[f"{GSTOP}_s{s}"] = root / CODES[GSIDE[step]].format(s)
    return out


def export_steps(present):
    """The step each checkpoint export records (export274, like export228, writes the checkpoint's own step into its
    meta): G's checkpoints and stage 272's R_stop exports."""
    out = {}
    for k, p in present.items():
        if side_of(k) in TRAJ + (RSTOP,):
            with np.load(p) as d:
                out[k] = int(json.loads(str(d["meta"]))["step"])
    return out


def export_check(root):
    """Described: the largest difference between the re-exported step-10,000 and step-20,000 codes and stage 274's
    exports of the same checkpoints (its GPUs), against the largest code value; whether the IDs agree."""
    out = {}
    for side, rel in STAGE274.items():
        for s in SEEDS:
            mine, theirs = Path(root) / CODES[side].format(s), Path(root) / rel.format(s)
            if not (mine.exists() and theirs.exists()):
                continue
            with np.load(mine) as a, np.load(theirs) as b:
                splits = ("train", "val", "test")
                same = all(np.array_equal(a[f"ids_{k}"], b[f"ids_{k}"]) for k in splits)
                diff = max(float(np.abs(a[f"code_{k}"].astype(np.float64) - b[f"code_{k}"]).max()) for k in splits)
                scale = max(float(np.abs(b[f"code_{k}"]).max()) for k in splits)
            out[f"{side}_s{s}"] = {"max_abs_difference": diff, "max_abs_code": scale, "same_ids": bool(same)}
    return out


# --- memorisation and agreement (cluster) ----------------------------------------------------------------------------


def memorised(codes, n_train, n_val):
    """Stage 188's measure per side on its top 20 components, each seed's own part against its own side's other seeds
    (stage 267's memorised(), with this stage's sides); for TEST_ONLY sides also with the test people alone as new."""
    import memorisation as M
    import seeds260

    labels = M.fold_labels(n_train)
    sides = [s for s in MEMORISED if labels_of(codes, s)]
    red = seeds260.reduced_codes(codes, sides, n_train)
    out, test_only = {}, {}
    for side in sides:
        rows = {seed_of(k): r for k, r in red.items() if side_of(k) == f"{side}pc{REDUCED}"}
        if len(rows) < MIN_SEEDS:
            continue
        t = time.time()
        out[side] = M.measure({s: (r[:, :n_train], r[:, n_train:]) for s, r in rows.items()}, labels)
        for seed, r in out[side].items():
            print(M.seed_line(f"{side} seed {seed}", r), flush=True)
        if side in TEST_ONLY:
            test_only[side] = M.measure({s: (r[:, :n_train], r[:, n_train + n_val:]) for s, r in rows.items()}, labels)
        print(f"memorisation {side}: {time.time() - t:.0f} s", flush=True)
    return out, test_only


def agreement_plan(labels):
    """Each seed of every AGREEING side predicts the other seeds' top 20 of its own side; E512's seeds and G_stop's
    also predict each other's top 20 (described)."""
    plan = {}
    for side in AGREEING:
        mine = labels_of(labels, side)
        for i in mine:
            plan[i] = [f"{side}pc{REDUCED}_s{seed_of(j)}" for j in mine if j != i]
    for x, y in CROSS:
        for i in labels_of(labels, x):
            plan[i] = plan.get(i, []) + [f"{y}pc{REDUCED}_s{seed_of(j)}" for j in labels_of(labels, y)]
    return {i: t for i, t in plan.items() if t}


def agreement(codes, n_train):
    import seed_stability as S
    import seeds260

    labels = [k for k in codes if side_of(k) in AGREEING]
    whole = {k: np.concatenate(codes[k], axis=1) for k in labels}
    n = next(iter(whole.values())).shape[1]
    allcodes = {**whole, **seeds260.reduced_codes(codes, [s for s in AGREEING if labels_of(labels, s)], n_train)}
    pairs, boots, _ = S.plan_pairs(allcodes, agreement_plan(labels), S.fold_list(n), S.counts_of(n), S.READOUTS,
                                   log=True)
    wp, wb = seeds260.within(pairs, boots)
    cells = {f"{x}-{y}": S.comparison(wp, wb, x, y) for x, y in CELLS
             if len(labels_of(labels, x)) >= MIN_SEEDS and len(labels_of(labels, y)) >= MIN_SEEDS}
    cross = {f"{x}_to_{y}": seeds260.cross_summary(pairs, x, y) for x, y in CROSS}
    pr = {k: seeds260.participation(whole[k], n_train) for k in labels}
    return {"cells": cells, "cross": cross, "participation": pr}, S.flatten(pairs)


# --- anatomy (cluster) -----------------------------------------------------------------------------------------------


def arm_stats(r2, boot, r2h, booth, readable):
    """M per side (the seeds' median of the view-averaged R2), all people and held out; each seed's M; the
    differences, paired over the shared resamples (stage 267's arm_stats with this stage's sides)."""
    import score251
    import width as W

    out = {"readable": int(readable.sum()), "M": {}, "seeds": {}, "diffs": {}}
    per = {}
    for side in ANATOMY:
        labs = [f"{side}_s{s}" for s in SEEDS if f"{side}_s{s}" in r2]
        if not labs:
            continue
        per[side] = (W.per_measure(r2, boot, labs), W.per_measure(r2h, booth, labs))
        (p, s), (q, t) = per[side]
        out["M"][side] = {"seeds": len(labs), "all": score251.summary(p[readable].mean(), s[:, readable].mean(1)),
                          "heldout": score251.summary(q[readable].mean(), t[:, readable].mean(1))}
        for lab in labs:
            out["seeds"][lab] = {"all": score251.seed_m(r2, lab, readable), "heldout": score251.seed_m(r2h, lab, readable)}
    for x, y in DIFFS:
        if x in per and y in per:
            blk = {}
            for i, key in enumerate(("all", "heldout")):
                d, ds = per[x][i][0] - per[y][i][0], per[x][i][1] - per[y][i][1]
                blk[key] = score251.summary(d[readable].mean(), ds[:, readable].mean(1))
            out["diffs"][f"{x}-{y}"] = blk
    return out


def anatomy(codes, a):
    """Stage 187's readout: stage 251's anatomy(), the same calls in the same order, with this stage's arm_stats."""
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
    folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=181), A.boot_indices(n - n_tr, seed=181)
    out = {"subjects": {"train": n_tr, "heldout": n - n_tr}, "measures": len(names)}
    for k in (0, W.RULE_K):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        r2, boot, r2h, booth = RT.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
        key = "whole" if k == 0 else "own"
        out[key] = arm_stats(r2, boot, r2h, booth, readable)
        print(f"anatomy {key}: {out[key]['readable']} readable; M held out "
              f"{json.dumps({x: round(m['heldout']['point'], 4) for x, m in out[key]['M'].items()})}", flush=True)
    return out


def score(out, a):
    import seeds260

    curves = curves_of(a.adni)
    stops = stops_of(curves)
    print(f"curves for seeds {sorted(curves)}; complete {sorted(stops)}; stopping points {json.dumps(stops)}", flush=True)
    found = paths(a.adni, stops)
    present = {k: p for k, p in found.items() if p.exists()}
    missing = sorted(k for k in found if k not in present)
    codes, absent, (n_train, n_new) = seeds260.load(present)
    with np.load(present[f"{REF}_s{SEEDS[0]}"]) as d:
        n_val = int(d["code_val"].shape[1])
    steps = export_steps(present)
    check = export_check(a.adni)
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new people ({n_val} validation)",
          flush=True)
    print(f"export steps {json.dumps(steps)}; re-exports against stage 274's {json.dumps(check)}", flush=True)
    result = {"loaded": sorted(codes), "missing": missing, "subjects": {"train": n_train, "new": n_new, "val": n_val},
              "units": {k: int(v[0].shape[2]) for k, v in codes.items()}, "curves": {str(s): c for s, c in curves.items()},
              "stops": {str(s): t for s, t in stops.items()}, "steps": steps, "export_check": check}
    result["memorisation"], result["memorisation_test"] = memorised(codes, n_train, n_val)
    Path(out).write_text(json.dumps(result, indent=1))
    result["agreement"], result["pairs"] = agreement(codes, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    result["anatomy"] = anatomy({k: str(present[k]) for k in present if side_of(k) in ANATOMY}, a)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def word_b(delta):
    if delta >= MARGIN_B:
        return "less memorisation"
    if delta <= -MARGIN_B:
        return "more memorisation"
    return "no difference"


def word_a(d):
    """Rule A on one table, held out: d = M(G_stop) - M(reference) with its interval."""
    if d["point"] <= -COST and d["hi"] < 0:
        return "costs anatomy"
    if d["point"] >= COST and d["lo"] > 0:
        return "gains anatomy"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "level"
    return "unresolved"


def word_s(d):
    if d["point"] <= -MARGIN_S and d["hi"] < 0:
        return "agrees less"
    if d["point"] >= MARGIN_S and d["lo"] > 0:
        return "agrees more"
    if abs(d["point"]) < MARGIN_S:
        return "no different"
    return "unresolved"


def reading(m_word, b_word, a_words, a_points, s_word, s_point):
    """One reading (NOTES.md, stage 267's words, fixed before results). a_words and a_points are per table."""
    costs = [f"anatomy ({t})" for t, w in a_words.items() if w == "costs anatomy"]
    if s_word == "agrees less":
        costs.append("seed agreement")
    open_costs = [f"anatomy ({t})" for t, w in a_words.items() if w == "unresolved" and a_points[t] <= -COST]
    if s_word == "unresolved" and s_point <= -MARGIN_S:
        open_costs.append("seed agreement")
    if m_word == "not memorised":
        if costs:
            return "prevents memorisation, at a cost", costs
        if open_costs:
            return "prevents memorisation, cost unresolved", open_costs
        return "sufficient", []
    if b_word == "less memorisation":
        return "reduces it, not enough", costs
    return "no help", costs


ANSWER_WORDS = {"sufficient": "is sufficient", "prevents memorisation, at a cost": "prevents it, at a cost",
                "prevents memorisation, cost unresolved": "prevents it, cost unresolved",
                "reduces it, not enough": "reduces it, not enough", "no help": "is no help"}


def answer(n, r):
    """The answer for one reading (NOTES.md)."""
    return f"{SUBJECT[n]} {ANSWER_WORDS[r]}"


def seed_complete(sc, s):
    """Gate T for one seed: a complete curve, and all ten checkpoints loaded, each export recording its step."""
    curve = sc.get("curves", {}).get(str(s))
    return (curve is not None and complete(curve)
            and all(f"{GSIDE[t]}_s{s}" in sc["loaded"] for t in CKPT_STEPS)
            and all(sc.get("steps", {}).get(f"{GSIDE[t]}_s{s}") == t for t in CKPT_STEPS))


def gate_p(sc, finals, curve_dir=None):
    """The pick: the stopping points scored are the rule's from the curves in score.json; the curve files copied back
    (if given) equal those curves; the log's three-decimal held-out losses agree with them."""
    out = {}
    for key, curve in sc.get("curves", {}).items():
        s = int(key)
        if not complete(curve):
            out[key] = {"complete": False, "passes": False}
            continue
        mine = stopping_point(curve)
        scored = sc.get("stops", {}).get(key)
        same_file = True
        if curve_dir is not None:
            p = Path(curve_dir) / f"G_s{s}.json"
            same_file = p.exists() and json.loads(p.read_text())["curve"] == curve
        rec = finals.get(G_RUN.format(s), {})
        logged = {t: rec[t]["heldout"] for t in rec if isinstance(t, int) and "heldout" in rec[t]}
        agree = len(logged) == len(curve) and all(
            abs(logged.get(r["step"], np.inf) - r["heldout_loss"]) <= ROUNDED for r in curve)
        out[key] = {"complete": True, "rule": mine, "scored": scored, "curve_file_equal": same_file,
                    "log_agrees": agree, "passes": mine == scored and same_file and agree}
    return out


def gate_rg(mem, cells, an):
    """The re-exports: G10k's and G20k's own-part drops, G20k's held-out M and its median top-20 a equal stage 274's
    G_10k's and G's, each within TOL. Every seed must be there (the drops depend on all three)."""
    drops = {side: {s: mem.get(side, {}).get(str(s), {}).get("own", {}).get("drop") for s in SEEDS}
             for side in GATE_RG_DROPS}
    m = {tb: an.get(tb, {}).get("M", {}).get(G20, {}).get("heldout", {}).get("point") for tb in TABLES}
    cell = cells.get(f"{G20}-{REF}")
    a = cell["C"]["kernel"]["a"]["median"] if cell else None
    ok = (all(v is not None and abs(v - GATE_RG_DROPS[side][s]) <= TOL for side, d in drops.items() for s, v in d.items())
          and all(v is not None and abs(v - GATE_RG_M[tb]) <= TOL for tb, v in m.items())
          and a is not None and abs(a - GATE_RG_A) <= TOL)
    return ok, {"drops": drops, "M": m, "a": a}


def gate_r272(mem, cells, an, steps):
    """R_stop scored again: its own-part drops, held-out M and median top-20 a equal stage 272's, each within TOL, and
    each of its exports records stage 272's stopping point. Every seed must be there."""
    drops = {s: mem.get(RSTOP, {}).get(str(s), {}).get("own", {}).get("drop") for s in SEEDS}
    m = {tb: an.get(tb, {}).get("M", {}).get(RSTOP, {}).get("heldout", {}).get("point") for tb in TABLES}
    cell = cells.get(f"{RSTOP}-{REF}")
    a = cell["C"]["kernel"]["a"]["median"] if cell else None
    st = {s: steps.get(f"{RSTOP}_s{s}") for s in SEEDS}
    ok = (all(v is not None and abs(v - GATE_R272_DROPS[s]) <= TOL for s, v in drops.items())
          and all(v is not None and abs(v - GATE_R272_M[tb]) <= TOL for tb, v in m.items())
          and a is not None and abs(a - GATE_R272_A) <= TOL
          and all(st[s] == R272_STOPS[s] for s in SEEDS))
    return ok, {"drops": drops, "M": m, "a": a, "steps": st}


def gates(sc, finals, curve_dir=None):
    import memorisation as M

    mem, cells = sc.get("memorisation", {}), sc.get("agreement", {}).get("cells", {})
    an = sc.get("anatomy", {})
    gp = gate_p(sc, finals, curve_dir)
    kept = [s for s in SEEDS if seed_complete(sc, s) and gp.get(str(s), {}).get("passes")
            and f"{GSTOP}_s{s}" in sc["loaded"]]
    ref_seeds = [s for s in SEEDS if f"{REF}_s{s}" in sc["loaded"]]
    t = {"G": len(kept) >= MIN_SEEDS, REF: len(ref_seeds) >= MIN_SEEDS}
    got_rm = {s: mem.get(REF, {}).get(str(s), {}).get("own", {}).get("drop") for s in GATE_RM}
    rm = all(v is not None and abs(v - GATE_RM[s]) <= TOL for s, v in got_rm.items())
    cell = next((cells[f"{x}-{REF}"] for x in (GSTOP, G20, RSTOP) if f"{x}-{REF}" in cells), None)
    got_rs = cell["A"]["kernel"]["a"]["median"] if cell else None
    rs = got_rs is not None and abs(got_rs - GATE_RS) <= TOL
    got_ra = {tb: an.get(tb, {}).get("M", {}).get(REF, {}).get("heldout", {}).get("point") for tb in TABLES}
    ra = all(v is not None and abs(v - GATE_RA[tb]) <= TOL for tb, v in got_ra.items())
    rg, got_rg = gate_rg(mem, cells, an)
    r272, got_r272 = gate_r272(mem, cells, an, sc.get("steps", {}))
    ga = M.gate_a(mem["ae512"], D_STAR) if "ae512" in mem else False
    return {"T": t, "kept": kept, "ref_seeds": ref_seeds, "P": gp, "R_M": rm, "R_M_values": got_rm, "R_S": rs,
            "R_S_value": got_rs, "R_A": ra, "R_A_values": got_ra, "R_G": rg, "R_G_values": got_rg, "R_272": r272,
            "R_272_values": got_r272, "A": ga}


def fmt(s):
    return f"{s['point']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def seed_text(rows):
    return "; ".join(f"s{seed} own {r['own']['train']:.3f} → {r['own']['new']:.3f} (drop {r['own']['drop']:+.3f}, "
                     f"share {r['memorised_share']:.2f}), whole {r['whole']['train']:.3f} → {r['whole']['new']:.3f}"
                     for seed, r in rows.items())


def kept_rows(rows, seeds):
    return {k: v for k, v in rows.items() if int(k) in seeds}


def median_drop(rows):
    return float(np.median([r["own"]["drop"] for r in rows.values()]))


def read_one(n, g, mem, cells, an):
    """Rules M, B, A and S for G_stop against reading n's reference, with the reading and its answer."""
    import memorisation as M

    ref = READINGS[n]
    seeds = g["kept"]
    rows = kept_rows(mem[GSTOP], seeds)
    ref_rows = kept_rows(mem[ref], seeds) if ref == G20 else mem[ref]  # G20: the same seeds' own step 20,000
    m_word = M.verdict_m(rows, D_STAR) if g["A"] else "unresolved"
    ref_drop, arm_drop = median_drop(ref_rows), median_drop(rows)
    delta_b = ref_drop - arm_drop
    b_word = word_b(delta_b)
    a_d = {tb: an[tb]["diffs"][f"{GSTOP}-{ref}"]["heldout"] for tb in TABLES}
    a_words = {tb: word_a(d) for tb, d in a_d.items()}
    cell = cells[f"{GSTOP}-{ref}"]
    s_word = word_s(cell["D"])
    r, named = reading(m_word, b_word, a_words, {tb: d["point"] for tb, d in a_d.items()}, s_word, cell["D"]["point"])
    return {"reference": ref, "seeds": seeds, "rule_m": m_word, "ref_drop": ref_drop, "arm_drop": arm_drop,
            "delta_b": delta_b, "rule_b": b_word, "rule_a": a_words, "a": a_d, "rule_s": s_word, "s": cell["D"],
            "a_arm": cell["C"]["kernel"]["a"]["median"], "a_ref": cell["A"]["kernel"]["a"]["median"], "reading": r,
            "named": named, "answer": answer(n, r), "rows": rows}


def trajectory(sc):
    """Described: G at every checkpoint (drops, rule M's word, held-out M, a, participation ratio)."""
    import memorisation as M

    mem, cells, an = sc["memorisation"], sc["agreement"]["cells"], sc["anatomy"]
    pr = sc["agreement"]["participation"]
    out = []
    for t in CKPT_STEPS:
        side = GSIDE[t]
        if side not in mem:
            continue
        row = {"step": t, "drops": {k: r["own"]["drop"] for k, r in mem[side].items()},
               "median_drop": median_drop(mem[side]), "rule_m": M.verdict_m(mem[side], D_STAR),
               "M": {tb: an[tb]["M"].get(side, {}).get("heldout", {}).get("point") for tb in TABLES}}
        cell = cells.get(f"{side}-{G20}")
        row["a"] = cell["C"]["kernel"]["a"]["median"] if cell else (
            cells[f"{G20}-{REF}"]["C"]["kernel"]["a"]["median"] if f"{G20}-{REF}" in cells else None)
        vals = [float(np.mean(pr[k])) for k in labels_of(pr, side)]
        row["participation"] = float(np.median(vals)) if vals else None
        out.append(row)
    below = [r["step"] for r in out if all(d < D_STAR for d in r["drops"].values())]
    return out, (below[0] if below else None)


def rules(score_path, finals_path, curve_dir=None, summary_path=None, json_path=None):
    import memorisation as M
    import score251

    sc = json.loads(Path(score_path).read_text())
    finals = score251.finals_of(Path(finals_path).read_text())
    g = gates(sc, finals, curve_dir)
    mem, cells, an = sc["memorisation"], sc["agreement"]["cells"], sc["anatomy"]
    v = {"gates": g, "readings": {}, "answers": {}}
    rs_text = "missing" if g["R_S_value"] is None else f"{g['R_S_value']:.6f}"
    rg, r272 = g["R_G_values"], g["R_272_values"]
    lines = ["Stage 280: do scan only, G's coarser grid and early stopping together stop E512 memorising? (rules in "
             "causal/stage280/NOTES.md)",
             f"people: {sc['subjects']}; missing exports: {sc['missing'] or 'none'}",
             f"d* {D_STAR} (stage 188); rule B margin {MARGIN_B}; rule S margin {MARGIN_S}; rule A margins {COST} / "
             f"{LEVEL} (stage 187)", ""]
    for key, r in g["P"].items():
        if r["complete"]:
            lines.append(f"gate P seed {key}: rule's stopping point {r['rule']}, scored {r['scored']}; curve file equal "
                         f"{r['curve_file_equal']}; log agrees {r['log_agrees']} → {'passes' if r['passes'] else 'FAILS'}")
        else:
            lines.append(f"gate P seed {key}: incomplete curve → FAILS")
    num = lambda x: "missing" if x is None else f"{x:.6f}"
    lines += [
        f"gate T (a complete curve, all ten checkpoints exported at their steps, gate P; at least two seeds): G "
        f"{'passes' if g['T']['G'] else 'FAILS'} (seeds {g['kept']}), E512 {'passes' if g['T'][REF] else 'FAILS'} "
        f"({len(g['ref_seeds'])})",
        f"gate R_M (E512's own-part drops, stage 260 S, within {TOL}): {'passes' if g['R_M'] else 'FAILS'} ("
        + ", ".join(f"s{s} {num(x)} ({GATE_RM[s]})" for s, x in g["R_M_values"].items()) + ")",
        f"gate R_S (E512's top-20 a, stage 260 S {GATE_RS}): {'passes' if g['R_S'] else 'FAILS'} ({rs_text})",
        f"gate R_A (E512's held-out M, stage 251): {'passes' if g['R_A'] else 'FAILS'} ("
        + ", ".join(f"{tb} {num(x)} ({GATE_RA[tb]})" for tb, x in g["R_A_values"].items()) + ")",
        f"gate R_G (the re-exports give stage 274's G and G_10k, within {TOL}): {'passes' if g['R_G'] else 'FAILS'} ("
        + "; ".join(f"{side} drops " + ", ".join(f"s{s} {num(x)} ({GATE_RG_DROPS[side][s]})" for s, x in d.items())
                    for side, d in rg["drops"].items())
        + "; G20k M " + ", ".join(f"{tb} {num(x)} ({GATE_RG_M[tb]})" for tb, x in rg["M"].items())
        + f"; G20k a {num(rg['a'])} ({GATE_RG_A}))",
        f"gate R_272 (R_stop scored again gives stage 272's, within {TOL}): {'passes' if g['R_272'] else 'FAILS'} ("
        + "drops " + ", ".join(f"s{s} {num(x)} ({GATE_R272_DROPS[s]})" for s, x in r272["drops"].items())
        + "; M " + ", ".join(f"{tb} {num(x)} ({GATE_R272_M[tb]})" for tb, x in r272["M"].items())
        + f"; a {num(r272['a'])} ({GATE_R272_A}); export steps "
        + ", ".join(f"s{s} {t} ({R272_STOPS[s]})" for s, t in r272["steps"].items()) + ")",
        f"gate A (ae512's own part drops by d* in at most one seed): {'passes' if g['A'] else 'FAILS'}", ""]
    read = g["R_M"] and g["R_S"] and g["R_A"] and g["R_G"] and g["R_272"] and g["T"][REF] and g["T"]["G"]
    if not read:
        lines.append("NOT READ: gate R_M, R_S, R_A, R_G, R_272 or T fails")
        v["answers"] = {n: "not read (a gate fails)" for n in READINGS}
    else:
        stops = ", ".join(f"s{s} {sc['stops'][str(s)]}" for s in g["kept"])
        two = len(g["kept"]) == 2
        for n, ref in READINGS.items():
            if ref == G20 and all(int(sc["stops"][str(s)]) == LAST for s in g["kept"]):
                lines += [f"READING {n} ({NAMES[n]}): DOES NOT STOP EARLY (every seed's lowest validation loss is at "
                          f"step {LAST}); rules not read", ""]
                v["answers"][n] = f"{SUBJECT[n]} does not stop early"
                continue
            r = read_one(n, g, mem, cells, an)
            lines += [
                f"READING {n} ({NAMES[n]}; {GSTOP} against {ref}) stopping points {stops}"
                f"{' (two seeds: the seed condition has probability 1/10)' if two else ''}:",
                f"   rule M: {r['rule_m'].upper()}  ({seed_text(r['rows'])})",
                f"   rule B: Δ_B = {r['ref_drop']:.3f} − {r['arm_drop']:.3f} = {r['delta_b']:+.3f} → {r['rule_b'].upper()}",
                *[f"   rule A ({tb}, held out): Δ_A = {fmt(r['a'][tb])} → {r['rule_a'][tb].upper()}" for tb in TABLES],
                f"   rule S: D = a({GSTOP}) − a({ref}) = {fmt(r['s'])} → {r['rule_s'].upper()} "
                f"(a {r['a_arm']:.3f} against {r['a_ref']:.3f})",
                f"   READING: {r['reading'].upper()}" + (f" ({', '.join(r['named'])})" if r["named"] else ""),
                f"   ANSWER: {r['answer'].upper()}" + (f" (costs: {', '.join(r['named'])})" if r["named"] else ""), ""]
            v["readings"][n] = {k: val for k, val in r.items() if k != "rows"}
            v["answers"][n] = r["answer"]
    lines += ["", "described:"]
    for side in MEMORISED:
        if side in mem:
            lines.append(f"   memorisation {side} ({M.verdict_m(mem[side], D_STAR)}; median drop "
                         f"{median_drop(mem[side]):.3f}): {seed_text(mem[side])}")
    for side, rows in sc.get("memorisation_test", {}).items():
        lines.append(f"   memorisation {side}, the 156 test people alone as new (no d* at that n): {seed_text(rows)}")
    traj, below = trajectory(sc)
    if traj:
        lines.append("   G's trajectory (step: drops s42 / s1 / s2, median, rule M; held-out M whole / own; a; "
                     "participation ratio):")
        for r in traj:
            d = r["drops"]
            m = r["M"]
            lines.append(f"      {r['step']:5d}: " + " / ".join(f"{d.get(str(s), float('nan')):+.3f}" for s in SEEDS)
                         + f", {r['median_drop']:.3f}, {r['rule_m']}; M "
                         + " / ".join("–" if m[tb] is None else f"{m[tb]:.4f}" for tb in TABLES)
                         + ("" if r["a"] is None else f"; a {r['a']:.3f}")
                         + ("" if r["participation"] is None else f"; PR {r['participation']:.1f}"))
        lines.append(f"   earliest step at which every seed's drop is under d*: {below if below else 'none'}")
    for key, curve in sc.get("curves", {}).items():
        lines.append(f"   G seed {key} validation curve (held-out InfoNCE): "
                     + ", ".join(f"{r['step']}: {r['heldout_loss']:.4f}" for r in sorted(curve, key=lambda r: r["step"])))
    lines.append("   export steps: " + ", ".join(f"{k} {t}" for k, t in sorted(sc.get("steps", {}).items())))
    for key, c in sc.get("export_check", {}).items():
        lines.append(f"   re-export {key} against stage 274's: largest difference {c['max_abs_difference']:.3g} "
                     f"(largest code value {c['max_abs_code']:.3g}); same IDs {c['same_ids']}")
    for key, cell in cells.items():
        x, y = key.split("-")
        lines.append(f"   agreement {key}: a {x} {cell['C']['kernel']['a']['median']:.3f}, {y} "
                     f"{cell['A']['kernel']['a']['median']:.3f}; D {fmt(cell['D'])}")
    for key, c in sc["agreement"]["cross"].items():
        if c:
            lines.append(f"   cross-arm a, {key.replace('_to_', ' → ')} top 20: median {c['median']:.3f} "
                         f"({c['min']:.3f}–{c['max']:.3f}, {c['pairs']} pairs)")
    pr = sc["agreement"]["participation"]
    for side in AGREEING:
        vals = [np.mean(pr[k]) for k in labels_of(pr, side)]
        if vals:
            lines.append(f"   participation ratio {side}: " + ", ".join(f"{x:.1f}" for x in vals))
    for tb in TABLES:
        m = an[tb]["M"]
        lines.append(f"   M {tb} ({an[tb]['readable']} measures), held out / all: "
                     + "; ".join(f"{x} {m[x]['heldout']['point']:.4f} / {m[x]['all']['point']:.4f}" for x in m))
        lines.append("      per seed, held out: " + ", ".join(f"{k} {r['heldout']:.4f}" for k, r in an[tb]["seeds"].items()))
        for key, d in an[tb]["diffs"].items():
            lines.append(f"      {key}: held out {fmt(d['heldout'])}; all {fmt(d['all'])}")
    lines.append(f"   {R_TRAJ_272}")
    for run, rec in sorted(finals.items()):
        last = rec.get(LAST, {})
        if "top1_new" in last or "train" in last:
            lines.append(f"   {run} step {LAST}: training terms {json.dumps(last.get('train', {}))}, top-1 new "
                         f"{last.get('top1_new')} (training {last.get('top1_train')}), held-out InfoNCE "
                         f"{last.get('heldout')}; gpu {rec.get('gpu')}")
    if read:
        lines += ["", "ANSWERS:"] + [f"   {n} ({NAMES[n]}): {v['answers'][n].upper()}" for n in READINGS]
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    if json_path:
        Path(json_path).write_text(json.dumps(v, indent=1, default=str))
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest"):
        s.add_argument(flag, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--finals", required=True)
    r.add_argument("--curves")
    r.add_argument("--summary")
    r.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.finals, a.curves, a.summary, a.json)


if __name__ == "__main__":
    main()
