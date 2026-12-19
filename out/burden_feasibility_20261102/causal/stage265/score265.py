"""Stage 265 (rules in causal/stage265/NOTES.md, written 18 Dec before this code or any run): do the recipe's TailCode,
its BatchNorm gauge and its cross-view prediction term add anything when put back on E512? Arms T (TailCode beside E's
linear map), Tr (T with the running gauge), P (the prediction term) and TP (both), against stage 251's E512, read with
  - stage 187's M held out (stage 251's anatomy() calls, by stage 260's reader functions: the old grid rules, the wide
    grid described, the readable measures the old reader's);
  - stage 260 part S's seed agreement a (each seed's whole code predicts each other seed's top 20 principal components)
    and stage 188's memorisation on each code's top 20 components, through stage 222's seed_stability.py and
    memorisation.py;
  - described: a20 (part X's matched test), the participation ratio, raw held-out TwoNN.

  python score265.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV    # cluster, CPU
  python score265.py rules SCORE --finals TXT [--tailshare DIR] [--summary TXT]                       # PC

Run with PYTHONPATH=<stage265>:<stage260>:<stage251>:<stage222>:<stage187>[:<stage90>]:<root>:shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
TABLES = ("whole", "own")
READERS = ("old", "wide")
RULE_READER = "old"  # the user's choice: the old reader rules, the wide one is described
ARMS = ("T", "Tr", "P", "TP")
RUN_NAME = {
    "E512": "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{}",
    "T": "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tail_s{}",
    "Tr": "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tailrun_s{}",
    "P": "adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc_s{}",
    "TP": "adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc_tail_s{}",
}
CODES = ("E512", *ARMS)  # read by every measure
RUNS = {  # side -> export, relative to the cluster checkout's adni/ folder
    "E512": f"stage251/exports/{RUN_NAME['E512']}.npz",
    **{x: f"stage265/exports/{RUN_NAME[x]}.npz" for x in ARMS},
    "E512_10k": f"stage251/exports_10k/{RUN_NAME['E512']}_step10k.npz",  # described
    **{f"{x}_10k": f"stage265/exports_10k/{RUN_NAME[x]}_step10k.npz" for x in ARMS},  # described
}
SIDES = tuple(RUNS)
COMPARISONS = {"T": ("T", "E512"), "P": ("P", "E512"), "TP": ("TP", "E512"), "G": ("Tr", "T")}
NAMES = {"T": "TailCode (C_T = T − E512)", "P": "the prediction term (C_P = P − E512)",
         "TP": "both (C_TP = TP − E512)", "G": "the running gauge in place of the BatchNorm gauge (C_G = Tr − T)"}
NAME_SHORT = {"T": "TailCode", "P": "the prediction term"}
DESCRIBED = {"T|P": ("TP", "P"), "P|T": ("TP", "T"), **{f"{x}_10k-{x}": (f"{x}_10k", x) for x in CODES}}
INTERACTION = (("TP", "T"), ("P", "E512"))  # (TP − T) − (P − E512)
GATE_R = {"whole": 0.227639, "own": 0.187444}  # stage 251's held-out M of E512 (old reader)
GATE_RS = 0.917144  # stage 260 part S's a(E512)
GATE_RM = {42: 0.466824, 1: 0.489592, 2: 0.439119}  # stage 260 part S's E512 own-part drops
TOL = 0.002
MIN_SEEDS = 2
GATE_L = 0.5
LAST, MIDDLE = 20000, 10000
ADDS, NONE, NONE_INTERVAL = 0.03, 0.01, 0.03  # stage 251's (stage 187's) margins
MARGIN_A = 0.03  # stage 184's null at n = 1,552, three seeds per arm
D_STAR = 0.027  # stage 188's family-wise null drop
REDUCED = 20
ORDER = {"not memorised": 0, "partly": 1, "memorised": 2}


def side_of(label):
    return label.rsplit("_s", 1)[0]


def seed_of(label):
    return int(label.rsplit("_s", 1)[1])


def paths(root):
    root = Path(root)
    return {f"{side}_s{s}": root / RUNS[side].format(s) for side in SIDES for s in SEEDS}


# --- anatomy (cluster): stage 251's anatomy() calls, read by stage 260's reader functions ------------------------------


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def seed_m(r2, label, readable):
    """One seed's M: its view-averaged R2, averaged over the readable measures (stage 251's)."""
    return float(np.mean([r2[label][v]["kernel"] for v in VIEWS], axis=0)[readable].mean())


def arm_stats(r2, boot, r2h, booth, readable):
    """M per side (width.per_measure), all and held out; each seed's M; the comparisons, the described differences and
    the interaction, each paired over the shared resamples (stage 251's arm_stats with this stage's pairs)."""
    import width as W

    out = {"readable": int(readable.sum()), "M": {}, "seeds": {}, "diffs": {}}
    per = {}
    for side in SIDES:
        labs = [f"{side}_s{s}" for s in SEEDS if f"{side}_s{s}" in r2]
        if not labs:
            continue
        per[side] = (W.per_measure(r2, boot, labs), W.per_measure(r2h, booth, labs))
        (p, s), (q, t) = per[side]
        out["M"][side] = {"seeds": len(labs), "all": summary(p[readable].mean(), s[:, readable].mean(1)),
                          "heldout": summary(q[readable].mean(), t[:, readable].mean(1))}
        for lab in labs:
            out["seeds"][lab] = {"all": seed_m(r2, lab, readable), "heldout": seed_m(r2h, lab, readable)}

    def diff(x, y, sign=1.0):
        return [(sign * (per[x][i][0] - per[y][i][0]), sign * (per[x][i][1] - per[y][i][1])) for i in range(2)]

    for name, (x, y) in {**COMPARISONS, **DESCRIBED}.items():
        if x in per and y in per:
            out["diffs"][name] = {key: summary(d[readable].mean(), ds[:, readable].mean(1))
                                  for key, (d, ds) in zip(("all", "heldout"), diff(x, y))}
    (a, b), (c, e) = INTERACTION
    if all(s in per for s in (a, b, c, e)):
        first, second = diff(a, b), diff(c, e)
        out["diffs"]["interaction"] = {
            key: summary((f[0] - g[0])[readable].mean(), (f[1] - g[1])[:, readable].mean(1))
            for key, f, g in zip(("all", "heldout"), first, second)}
    return out


def anatomy(codes, a):
    """Stage 251's anatomy() (the same calls in the same order), read by stage 260's old and wide readers on each
    table; the readable measures are the old reader's (stage 260's A2)."""
    import adni_anchors as A
    import code_to_code as T
    import own_parts as O
    import panel_check
    import recross as RC
    import score260 as W260
    import shared_measures as SM
    import width as W

    old = W260.GRIDS["old"]
    if (tuple(panel_check.GAMMAS) != old["gammas"] or tuple(panel_check.ALPHAS) != old["alphas"]
            or not np.allclose(A.RIDGE_ALPHAS, old["ridge"])):
        raise SystemExit("the old grid is not stage 187's reader's")
    reps, ids = A.representations(codes, {}, [], a.bank2)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
    folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=181), A.boot_indices(n - n_tr, seed=181)
    out = {"subjects": {"train": n_tr, "heldout": n - n_tr}, "measures": len(names),
           **{reader: {} for reader in READERS}, "settings": {reader: {} for reader in READERS}}
    original = RC.predict_k
    try:
        for k in (0, W.RULE_K):
            y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
            y = np.vstack([y_tr, y_he])
            key = "whole" if k == 0 else "own"
            readable = None
            for reader in READERS:
                RC.predict_k = W260.make_predict_k(W260.GRIDS[reader])
                W260.RECORD.clear()
                r2, boot, r2h, booth = W260.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
                if readable is None:
                    readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
                out[reader][key] = arm_stats(r2, boot, r2h, booth, readable)
                out["settings"][reader][key] = W260.settings_summary(W260.RECORD, W260.GRIDS[reader])
                print(f"anatomy {key} ({reader}): {out[reader][key]['readable']} readable; M held out "
                      f"{json.dumps({x: round(m['heldout']['point'], 4) for x, m in out[reader][key]['M'].items()})}",
                      flush=True)
    finally:
        RC.predict_k = original
    return out


# --- seed agreement, memorisation, TwoNN (cluster): stage 260 part S's measures with this stage's arms ---------------


def load_codes(found):
    """label -> (training (2, n, d), new (2, m, d)) for the five codes' final exports, all holding the same subjects in
    one order (stage 260's seeds260.load)."""
    import seeds260

    return seeds260.load({k: p for k, p in found.items() if side_of(k) in CODES})


def arm(labels, side):
    return [k for k in labels if side_of(k) == side]


def reduced_codes(codes, n_train):
    """label -> each code's top REDUCED principal components over every subject, fitted on the training subjects."""
    import seed_stability as S

    fit = np.arange(n_train)
    return {f"{side_of(k)}pc{REDUCED}_s{seed_of(k)}": S.reduce(np.concatenate(codes[k], axis=1), fit, REDUCED)
            for k in codes}


def agreement_plan(labels):
    """Part S's test: each seed's whole code predicts each other seed's top 20 of its own arm. Part X's a20
    (described): each seed's top 20 predicts each other seed's top 20."""
    plan = {}
    for side in CODES:
        mine = arm(labels, side)
        for i in mine:
            plan[i] = [f"{side}pc{REDUCED}_s{seed_of(j)}" for j in mine if j != i]
            plan[f"{side}pc{REDUCED}_s{seed_of(i)}"] = [f"{side}pc{REDUCED}_s{seed_of(j)}" for j in mine if j != i]
    return {i: t for i, t in plan.items() if t}


def split_pairs(pairs, boots):
    """Part S's pairs (X_sI -> Xpc20_sJ) relabelled (X_sI, X_sJ), and part X's (Xpc20_sI -> Xpc20_sJ) relabelled
    (Xtop_sI, Xtop_sJ), so that seed_stability.comparison reads each as one side."""
    out = {"a": ({}, {}), "a20": ({}, {})}
    for (i, j), rec in pairs.items():
        si, sj = side_of(i), side_of(j)
        if not sj.endswith(f"pc{REDUCED}"):
            continue
        base = sj[: -len(f"pc{REDUCED}")]
        if si == base:
            kind, key = "a", (i, f"{base}_s{seed_of(j)}")
        elif si == sj:
            kind, key = "a20", (f"{base}top_s{seed_of(i)}", f"{base}top_s{seed_of(j)}")
        else:
            continue
        out[kind][0][key] = rec
        if (i, j) in boots:
            out[kind][1][key] = boots[(i, j)]
    return out


def agreement(codes, n_train):
    import seed_stability as S
    import seeds260

    whole = {k: np.concatenate(codes[k], axis=1) for k in codes}
    n = next(iter(whole.values())).shape[1]
    allcodes = {**whole, **reduced_codes(codes, n_train)}
    pairs, boots, _ = S.plan_pairs(allcodes, agreement_plan(list(codes)), S.fold_list(n), S.counts_of(n), S.READOUTS,
                                   log=True)
    split = split_pairs(pairs, boots)
    cells = {}
    for name, (x, y) in COMPARISONS.items():
        if len(arm(codes, x)) >= MIN_SEEDS and len(arm(codes, y)) >= MIN_SEEDS:
            cells[name] = S.comparison(*split["a"], x, y)
            cells[f"{name} a20"] = S.comparison(*split["a20"], f"{x}top", f"{y}top")
    sides = {}
    for side in CODES:
        p = {k: v for k, v in split["a"][0].items() if side_of(k[0]) == side}
        if p:
            sides[side] = S.arm_summary(p)
    pr = {k: seeds260.participation(whole[k], n_train) for k in codes}
    return {"cells": cells, "sides": sides, "participation": pr}, S.flatten(pairs)


def memorised(codes, n_train):
    """Stage 188's measure per code, each seed's own part against its own arm's other seeds, on top-20 components."""
    import memorisation as M

    labels = M.fold_labels(n_train)
    red = reduced_codes(codes, n_train)
    out = {}
    for side in CODES:
        group = {seed_of(k): (r[:, :n_train], r[:, n_train:]) for k, r in red.items()
                 if side_of(k) == f"{side}pc{REDUCED}"}
        if len(group) >= MIN_SEEDS:
            t = time.time()
            out[side] = M.measure(group, labels)
            for seed, r in out[side].items():
                print(M.seed_line(f"{side} seed {seed}", r), flush=True)
            print(f"memorisation {side}: {time.time() - t:.0f} s", flush=True)
    return out


def twonn(m):
    """Stage 107's TwoNN (stage 242's twonn_rows over every row): (n - 1) / sum log(r2 / r1)."""
    sq = (m * m).sum(1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * m @ m.T, 0.0))
    np.fill_diagonal(d, np.inf)
    near = np.maximum(np.partition(d, 1, axis=1)[:, :2], 1e-12)
    near.sort(1)
    return float((len(m) - 1) / np.log(near[:, 1] / near[:, 0]).sum())


def heldout_twonn(codes, n_train):
    """Described: raw TwoNN of each code on the new subjects, each view standardized on the training subjects (units
    that do not vary there dropped) and the two views averaged (stage 242's m), no calibration."""
    out = {}
    for k, (train, new) in codes.items():
        mean, sd = train.mean(1, keepdims=True), train.std(1, keepdims=True)
        keep = (sd[0, 0] > 1e-12) & (sd[1, 0] > 1e-12)
        z = (new - mean)[:, :, keep] / sd[:, :, keep]
        out[k] = twonn((z[0] + z[1]) / 2)
    return out


def score(out, a):
    found = paths(a.adni)
    codes = {k: str(p) for k, p in found.items() if p.exists()}
    missing = sorted(k for k, p in found.items() if not p.exists())
    print(f"loaded {sorted(codes)}; missing {missing}", flush=True)
    result = {"loaded": sorted(codes), "missing": missing}
    finals, _, (n_train, n_new) = load_codes({k: Path(p) for k, p in codes.items()})
    result["subjects"] = {"train": n_train, "new": n_new}
    result["units"] = {k: int(v[0].shape[2]) for k, v in finals.items()}
    Path(out).write_text(json.dumps(result, indent=1))
    result["twonn"] = heldout_twonn(finals, n_train)
    result["memorisation"] = memorised(finals, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    result["agreement"], result["pairs"] = agreement(finals, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    result["anatomy"] = anatomy(codes, a)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) ----------------------------------------------------------------------------------------------------

TOP1 = re.compile(r"^step +(\d+) val top-1 ([0-9.]+) \(train ([0-9.]+)\).*held-out loss ([0-9.]+)")
TRAIN_LOSS = re.compile(r"^step +(\d+) ((?:[a-z_]+ [0-9.naif-]+ )+)[0-9.]+s/step")
GPU = re.compile(r"^gpu (.+)$")
CHANGE = re.compile(r"^(stage 265: .*|cross-view prediction weight .*)$")
PREDICT_LINES = re.compile(r"^predict lines (\d+) finite (\d+)$")


def finals_of(text):
    """The score job's finals.txt ("RUN: line") -> {run: {step: {...}, "gpu", "change": [...], "predict": (n, finite)}}."""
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
        elif m := GPU.match(rest):
            rec["gpu"] = m[1].strip()
        elif m := PREDICT_LINES.match(rest):
            rec["predict"] = (int(m[1]), int(m[2]))
        elif m := CHANGE.match(rest):
            rec.setdefault("change", []).append(m[1])
    return out


def gate_l(finals, loaded):
    """Per exported seed of each arm: the training InfoNCE's 50-step average at step 20,000 at most half its step-50
    value (stage 222's L1)."""
    out = {x: {} for x in ARMS}
    for x in ARMS:
        for s in SEEDS:
            if f"{x}_s{s}" not in loaded:
                continue
            run = RUN_NAME[x].format(s)
            rec = finals.get(run, {})
            logged = sorted(k for k, v in rec.items() if isinstance(k, int) and "global" in v.get("train", {}))
            first = rec[logged[0]]["train"]["global"] if logged else None
            last = rec.get(LAST, {}).get("train", {}).get("global")
            ok = first is not None and last is not None and logged[0] < LAST and last <= GATE_L * first
            out[x][run] = {"first_step": logged[0] if logged else None, "first": first, "last": last, "passes": bool(ok)}
    return out


def expected_change(x):
    """The log lines gate K looks for, per arm."""
    want = []
    if x in ("T", "Tr", "TP"):
        want.append(("stage 265: TailCode branch beside the linear map", f"gauge {'running' if x == 'Tr' else 'batch'}"))
        want.append(("stage 265: TailCode features scaled to E's untrained map", "over the first 32 training subjects"))
    if x in ("P", "TP"):
        want.append(("cross-view prediction weight 1.0 maps linear target gap momentum 0.996 whitening ridge 0.1", ""))
    return want


def gate_k(finals, loaded):
    """Per exported seed of each arm: its log states its change (a tail run also its feature scale, amendment of 18 Dec),
    and a P or TP run's prediction loss is finite at every 50-step line (at least 400 of them)."""
    out = {x: {} for x in ARMS}
    for x in ARMS:
        for s in SEEDS:
            if f"{x}_s{s}" not in loaded:
                continue
            run = RUN_NAME[x].format(s)
            rec = finals.get(run, {})
            lines = rec.get("change", [])
            ok = all(any(a in ln and b in ln for ln in lines) for a, b in expected_change(x))
            if x in ("T", "Tr", "P"):  # the arm's other change must be absent
                other = "cross-view prediction weight" if x in ("T", "Tr") else "stage 265: TailCode branch"
                ok &= not any(other in ln for ln in lines)
            if x in ("P", "TP"):
                n, finite = rec.get("predict", (0, 0))
                ok &= n >= LAST // 50 and finite == n
            out[x][run] = bool(ok)
    return out


def separated(first, second):
    return bool(first) and bool(second) and min(first) > max(second)


def word_m(d, first, second):
    """One comparison on one table, held out (NOTES.md): adds, none, costs or part."""
    if d["point"] >= ADDS and d["lo"] > 0 and separated(first, second):
        return "adds"
    if abs(d["point"]) <= NONE and d["lo"] >= -NONE_INTERVAL and d["hi"] <= NONE_INTERVAL:
        return "none"
    if d["point"] <= -ADDS and d["hi"] < 0 and separated(second, first):
        return "costs"
    return "part"


def verdict_m(words):
    """The comparison's M verdict from its two tables' words."""
    for w in ("adds", "none", "costs"):
        if all(words[t] == w for t in TABLES):
            return w
    return "mixed"


def word_a(d, m=MARGIN_A):
    if d["point"] >= m and d["lo"] > 0:
        return "agrees more"
    if abs(d["point"]) < m:
        return "no different"
    if d["point"] <= -m and d["hi"] < 0:
        return "agrees less"
    return "described"


def memorises_less(word):
    return word in ("partly", "not memorised")


def reading_piece(vm, wa):
    """TailCode's or the prediction term's reading (NOTES.md): put back, leave out, or described."""
    if vm == "adds" and wa != "agrees less":
        return "put back"
    if vm in ("none", "costs") or wa == "agrees less":
        return "leave out"
    return "described"


def reading_both(vm, wa, alone_m):
    """C_TP: the same words; beside them, what its M verdict says against the pieces' own M verdicts (alone_m: piece ->
    M verdict). TP adds while neither piece adds: the two act only together. TP none or costs while a piece adds: the
    other piece cancels it."""
    word = reading_piece(vm, wa)
    adds = [p for p in ("T", "P") if alone_m.get(p) == "adds"]
    extra = ""
    if vm == "adds" and not adds:
        extra = "the two act only together"
    elif vm in ("none", "costs") and adds:
        extra = " and ".join(f"{'the prediction term' if p == 'T' else 'TailCode'} cancels {NAME_SHORT[p]}" for p in adds)
    return word, extra


def reading_gauge(vm, wa):
    if vm in ("none", "adds") and wa != "agrees less":
        return "the running gauge is preferred wherever TailCode is used"
    if vm == "costs" or wa == "agrees less":
        return "the BatchNorm gauge is kept"
    return "described"


def gates(sc, finals):
    loaded = sc["loaded"]
    seeds = {side: sum(side_of(k) == side for k in loaded) for side in CODES}
    an = sc["anatomy"][RULE_READER]
    got_r = {t: an[t]["M"].get("E512", {}).get("heldout", {}).get("point") for t in TABLES}
    gate_r = all(got_r[t] is not None and abs(got_r[t] - GATE_R[t]) <= TOL for t in TABLES)
    side = sc["agreement"]["sides"].get("E512")
    got_rs = side["a"]["median"] if side else None
    gate_rs = got_rs is not None and abs(got_rs - GATE_RS) <= TOL
    rows = sc["memorisation"].get("E512", {})
    got_rm = {s: (rows[str(s)]["own"]["drop"] if str(s) in rows else None) for s in GATE_RM}
    gate_rm = all(got_rm[s] is not None and abs(got_rm[s] - GATE_RM[s]) <= TOL for s in GATE_RM)
    gate_t = {x: seeds[x] >= MIN_SEEDS for x in CODES}
    gl, gk = gate_l(finals, loaded), gate_k(finals, loaded)
    gate_lx = {x: bool(gl[x]) and all(r["passes"] for r in gl[x].values()) for x in ARMS}
    gate_kx = {x: bool(gk[x]) and all(gk[x].values()) for x in ARMS}
    ok = gate_r and gate_rs and gate_rm and all(gate_t.values()) and all(gate_lx.values()) and all(gate_kx.values())
    return {"pass": ok, "seeds": seeds, "R": gate_r, "R_values": got_r, "R_S": gate_rs, "R_S_value": got_rs,
            "R_M": gate_rm, "R_M_values": got_rm, "T": gate_t, "L": gate_lx, "L_detail": gl, "K": gate_kx,
            "K_detail": gk}


def passes(ok):
    return "passes" if ok else "FAILS"


def num(x):
    return "missing" if x is None else f"{x:.6f}"


def loss_pair(r):
    return "missing" if r["first"] is None or r["last"] is None else f"{r['first']:.3f} → {r['last']:.3f}"


def fmt(s):
    return f"{s['point']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def seed_values(an, table, side):
    return [v["heldout"] for k, v in an[table]["seeds"].items() if side_of(k) == side]


def mem_text(rows):
    return "; ".join(f"s{seed} own {r['own']['train']:.3f} → {r['own']['new']:.3f} (drop {r['own']['drop']:+.3f}, "
                     f"share {r['memorised_share']:.2f})" for seed, r in rows.items())


def tail_shares(folder):
    """Described: each tail arm's TailCode share of its code's variance on new subjects (tailshare265.py's files)."""
    out = {}
    if folder and Path(folder).exists():
        for f in sorted(Path(folder).glob("tailshare_*.json")):
            out[f.stem.replace("tailshare_", "")] = json.loads(f.read_text())
    return out


def rules(score_path, finals_path, tailshare=None, summary_path=None):
    import memorisation as M

    sc = json.loads(Path(score_path).read_text())
    finals = finals_of(Path(finals_path).read_text()) if finals_path and Path(finals_path).exists() else {}
    g = gates(sc, finals)
    an = sc["anatomy"][RULE_READER]
    cells, mem = sc["agreement"]["cells"], sc["memorisation"]
    v = {"gates": g}
    lines = ["Stage 265: do TailCode, its BatchNorm gauge and the prediction term add anything put back on E512? (rules in "
             "causal/stage265/NOTES.md)",
             f"subjects: anatomy {sc['anatomy']['subjects']}, agreement {sc['subjects']}; readable "
             f"measures: whole {an['whole']['readable']}, own {an['own']['readable']}; missing exports: "
             f"{', '.join(sc['missing']) or 'none'}",
             f"seeds loaded: {g['seeds']}", "",
             f"gate R (E512's held-out M, old reader, stage 251's within {TOL}): {passes(g['R'])} ("
             + ", ".join(f"{t} {num(g['R_values'][t])} (stage 251 {GATE_R[t]:.6f})" for t in TABLES) + ")",
             f"gate R_S (E512's a, part S's {GATE_RS:.6f} within {TOL}): {passes(g['R_S'])} ({num(g['R_S_value'])})",
             f"gate R_M (E512's own-part drops, part S's within {TOL}): {passes(g['R_M'])} ("
             + ", ".join(f"s{s} {num(x)} (part S {GATE_RM[s]:.6f})" for s, x in g["R_M_values"].items()) + ")",
             "gate T (at least two seeds): " + ", ".join(f"{x} {passes(ok)}" for x, ok in g["T"].items()),
             "gate L (training InfoNCE at step 20,000 at most half its step-50 value): " + "; ".join(
                 f"{x} {passes(g['L'][x])} (" + ", ".join(f"{run.rsplit('_', 1)[1]} {loss_pair(r)}"
                                                         for run, r in g["L_detail"][x].items()) + ")" for x in ARMS),
             "gate K (the change is in the run): " + ", ".join(f"{x} {passes(g['K'][x])}" for x in ARMS),
             ""]
    two = [x for x in CODES if g["seeds"][x] == 2]
    if two:
        lines.append(f"with two seeds in {', '.join(two)}, a seed condition involving it has probability 1/10 under "
                     "exchangeable seeds (1/20 with three against three)")
    if not g["pass"]:
        lines.append("NOT READ: a gate fails")
        v["reading"] = "not read (a gate fails)"
    else:
        words = {}
        lines.append("COMPARISONS (held out; M: adds Δ ≥ .03, interval above 0, every seed of the first above every seed "
                     "of the second; none |Δ| ≤ .01, interval within ±.03; costs the mirror; part otherwise. a: m .03):")
        for name, (x, y) in COMPARISONS.items():
            tw = {}
            for t in TABLES:
                d = an[t]["diffs"][name]["heldout"]
                fx, fy = seed_values(an, t, x), seed_values(an, t, y)
                tw[t] = word_m(d, fx, fy)
                lines.append(f"   {NAMES[name]}, M {t}: {fmt(d)} → {tw[t].upper()}; seeds {x} "
                             + " ".join(f"{m:.4f}" for m in sorted(fx)) + f" | {y} "
                             + " ".join(f"{m:.4f}" for m in sorted(fy)))
            vm = verdict_m(tw)
            cell = cells[name]
            wa = word_a(cell["D"])
            a_x, a_y = cell["C"]["kernel"]["a"]["median"], cell["A"]["kernel"]["a"]["median"]
            lines.append(f"   {NAMES[name]}, a: D {fmt(cell['D'])} → {wa.upper()} (a {x} {a_x:.3f}, {y} {a_y:.3f})")
            lines.append(f"   {NAMES[name]}: M VERDICT {vm.upper()}")
            words[name] = {"tables": tw, "M": vm, "a": wa, "D_a": cell["D"]}
        mwords = {}
        for side in CODES:
            mwords[side] = M.verdict_m(mem[side], D_STAR) if side in mem else "missing"
            lines.append(f"   memorisation, {side}: {mwords[side].upper()}" + (
                " (memorises less than E512)" if side != "E512" and memorises_less(mwords[side]) else "")
                + (f"; {mem_text(mem[side])}" if side in mem else ""))
        pieces = {p: reading_piece(words[p]["M"], words[p]["a"]) for p in ("T", "P")}
        both, extra = reading_both(words["TP"]["M"], words["TP"]["a"], {p: words[p]["M"] for p in ("T", "P")})
        gauge = reading_gauge(words["G"]["M"], words["G"]["a"])
        lines += ["", "READING:",
                  f"   TailCode: {pieces['T'].upper()} (M {words['T']['M']}, a {words['T']['a']})",
                  f"   the prediction term: {pieces['P'].upper()} (M {words['P']['M']}, a {words['P']['a']})",
                  f"   both: {both.upper()} (M {words['TP']['M']}, a {words['TP']['a']})" + (f"; {extra}" if extra else ""),
                  f"   the gauge: {gauge.upper()} (M {words['G']['M']}, a {words['G']['a']})"
                  + ("" if pieces["T"] == "put back" else "; TailCode is not put back, so this is described for the "
                     "recipe C, where the BatchNorm gauge still sits")]
        gains = [x for x in ARMS if memorises_less(mwords[x])]
        if gains:
            lines.append(f"   memorises less than E512 (a gain of its own): {', '.join(gains)}")
        v.update({"words": words, "memorisation": mwords, "pieces": pieces, "both": [both, extra], "gauge": gauge})
    lines += ["", "described:"]
    for reader in READERS:
        a2 = sc["anatomy"][reader]
        for t in TABLES:
            lines.append(f"   M ({reader} reader), {t}, held out | all: " + "; ".join(
                f"{x} {s['heldout']['point']:.4f} ({s['heldout']['lo']:.3f}–{s['heldout']['hi']:.3f}) | "
                f"{s['all']['point']:.4f}" for x, s in a2[t]["M"].items()))
            lines.append(f"   differences ({reader} reader), {t}: " + "; ".join(
                f"{k} held out {fmt(d['heldout'])}, all {fmt(d['all'])}" for k, d in a2[t]["diffs"].items()))
            st = sc["anatomy"]["settings"][reader][t]["all"]
            if st:
                lines.append(f"   grid ends ({reader} reader), {t}: gamma low {st['gamma_low']:.2f} high "
                             f"{st['gamma_high']:.2f}, alpha low {st['alpha_low']:.2f} high {st['alpha_high']:.2f}, "
                             f"ridge (first) low {st['first_low']:.2f} high {st['first_high']:.2f}")
        if reader == "old":
            for t in TABLES:
                lines.append(f"   each seed's M (old reader), {t}, held out | all: " + "; ".join(
                    f"{k} {s['heldout']:.4f} | {s['all']:.4f}" for k, s in a2[t]["seeds"].items()))
    if g["pass"] and RULE_READER == "old":
        wide = sc["anatomy"]["wide"]
        changed = []
        for name, (x, y) in COMPARISONS.items():
            for t in TABLES:
                w = word_m(wide[t]["diffs"][name]["heldout"], seed_values(wide, t, x), seed_values(wide, t, y))
                if w != v["words"][name]["tables"][t]:
                    changed.append(f"{name} {t}: {v['words'][name]['tables'][t]} → {w}")
        lines.append("   the wide reader changes " + (", ".join(changed) if changed else "no comparison's word"))
    for name, cell in cells.items():
        if name.endswith("a20") or name in COMPARISONS:
            x, y = (COMPARISONS[name.split()[0]])
            lines.append(f"   a{' (a20, part X)' if name.endswith('a20') else ''}, {x} − {y}: {x} "
                         f"{cell['C']['kernel']['a']['median']:.3f}, {y} {cell['A']['kernel']['a']['median']:.3f}; "
                         f"D {fmt(cell['D'])}; P {cell['C']['kernel']['P']['median']:.3f} vs "
                         f"{cell['A']['kernel']['P']['median']:.3f}")
    pr = sc["agreement"]["participation"]
    lines.append("   participation ratio (views averaged): " + "; ".join(
        f"{side} " + ", ".join(f"{np.mean(pr[k]):.1f}" for k in arm(pr, side)) for side in CODES))
    lines.append("   held-out TwoNN (raw, views' mean, 431 new subjects): " + "; ".join(
        f"{side} " + ", ".join(f"{sc['twonn'][k]:.2f}" for k in arm(sc["twonn"], side)) for side in CODES))
    for side in CODES:
        if side in mem:
            lines.append(f"   memorisation, {side}: whole " + ", ".join(
                f"s{s} {r['whole']['train']:.3f} → {r['whole']['new']:.3f}" for s, r in mem[side].items())
                + "; shared " + ", ".join(f"s{s} {r['shared']['train']:.3f} → {r['shared']['new']:.3f}"
                                          for s, r in mem[side].items()))
    shares = tail_shares(tailshare)
    for run, rec in shares.items():
        lines.append(f"   TailCode share of the code's variance on new subjects, {run}: " + json.dumps(rec))
    if finals:
        lines.append("   logs (step: top-1 new / training, held-out InfoNCE; training terms):")
        for run, rec in finals.items():
            if "gpu" in rec:
                lines.append(f"      {run}: gpu {rec['gpu']}")
            for step in sorted(k for k in rec if isinstance(k, int)):
                r = rec[step]
                parts = []
                if "top1_new" in r:
                    parts.append(f"top-1 {r['top1_new']:.3f} / {r['top1_train']:.3f}, held-out {r['heldout']:.3f}")
                if "train" in r:
                    parts.append(" ".join(f"{k} {x:.3f}" for k, x in r["train"].items()))
                lines.append(f"      {run} step {step}: " + "; ".join(parts))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1, default=str))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    for name in ("adni", "bank2", "anchors", "freesurfer", "manifest"):
        s.add_argument(f"--{name}", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--finals")
    r.add_argument("--tailshare")
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.finals, a.tailshare, a.summary)


if __name__ == "__main__":
    main()
