"""Stage 260, part S (rules in causal/stage260/NOTES.md, written 18 Dec before this code or any of its results):
E512's seed agreement and memorisation against c512, with ae512 and P512 described, stage 184's 64-unit top-20 cell
and stage 188's 20-unit contrastive memorisation as gates. No training; exports only.

  python seeds260.py score OUT --adni DIR                       # cluster, CPU: aggregates only
  python seeds260.py rules SCORE [--summary TXT] [--json JSON]  # PC

Agreement is stage 184's a as stage 184 read its 64-unit codes: each seed's whole code predicts each other seed's top
20 principal components (fitted on the training subjects), K', five folds over every subject, views averaged, the
median over the six ordered pairs. Memorisation is stage 188's measure with each wide code entering as its top 20
principal components. Both measures are stage 222's copies of seed_stability.py (daf32adad324) and memorisation.py
(ae0cecd5ed06), unchanged.

Run with PYTHONPATH=<stage260>:<stage222>:. Everything written is an aggregate over subjects.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import memorisation as M
import seed_stability as S

SEEDS = (42, 1, 2)
REDUCED = 20  # stage 184's: a wide code's targets are its top 20 principal components
WIDE = {  # side -> export, relative to the cluster checkout's adni/ folder
    "E512": "stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{}.npz",
    "P512": "stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aerecon_s{}.npz",
    "c512": "stage150/c512/exports/adni_n4_96_codebatch_predict1_c512_20k_j3_s{}.npz",
    "ae512": "stage175/ae96_u512_s{}/trained.npz",
    "c64": "stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s{}.npz",
    "ae64": "stage175/ae96_u64_s{}/trained.npz",
}
NARROW = {"c20": "stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{}.npz"}  # gate R_M: stage 188's codes
MEMORISED = ("E512", "c512", "ae512", "P512")  # stage 188's measure on their top 20 components
CROSS = (("E512", "c512"), ("c512", "E512"))  # described: one arm's seeds predict the other's top 20
CELLS = (("E512", "c512"), ("E512", "ae512"), ("P512", "c512"), ("ae512", "c512"), ("P512", "E512"), ("c64", "ae64"))
RULE_CELL = "E512-c512"
GATE_CELL = "c64-ae64"
GATE_RS = {"c64": 0.653065, "ae64": 0.963985}  # stage 184's 2mm_64_top20 cell: each side's median kernel a
GATE_RM = {42: 0.489357, 1: 0.444611, 2: 0.460270}  # stage 188's contrastive 2 mm own-part drops
TOL = 0.002
MARGIN = 0.03  # stage 184's null at n = 1,552 with three seeds per arm
D_STAR = 0.027  # stage 188's family-wise null drop
MIN_SEEDS = 2
ORDER = {"not memorised": 0, "partly": 1, "memorised": 2}


# --- loading (cluster) -------------------------------------------------------------------------------------------


def paths(root):
    """label -> path for every arm and seed (stage 222's batches.paths, with this stage's arms)."""
    r = Path(root)
    return {f"{side}_s{s}": r / pattern.format(s) for side, pattern in {**WIDE, **NARROW}.items() for s in SEEDS}


def load(paths_):
    """label -> (training (2, n, d), new (2, m, d)) for every export that exists, after checking that all hold the same
    subjects in one order (training, then validation and test, as stage 188 reads them). Stage 222's batches.load."""
    codes, ids, missing = {}, None, []
    for label, path in paths_.items():
        if not Path(path).exists():
            missing.append(label)
            continue
        with np.load(path) as d:
            these = (d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str))
            train = np.asarray(d["code_train"], dtype=np.float64)
            new = np.concatenate([d["code_val"], d["code_test"]], axis=1).astype(np.float64)
        if ids is None:
            ids = these
        elif not (np.array_equal(ids[0], these[0]) and np.array_equal(ids[1], these[1])):
            raise SystemExit(f"{path}: its subjects differ from the first export's")
        if train.shape[0] != 2 or not (np.isfinite(train).all() and np.isfinite(new).all()):
            raise SystemExit(f"{path}: expected two views of finite codes, got {train.shape}")
        codes[label] = (train, new)
    if ids is None:
        raise SystemExit("no export found")
    return codes, missing, (len(ids[0]), len(ids[1]))


def arm(labels, side):
    return [k for k in labels if S.side_of(k) == side]


def seed_of(label):
    return int(label.split("_s")[1])


# --- the measures (cluster) --------------------------------------------------------------------------------------


def reduced_codes(codes, sides, n_train):
    """label -> each wide code's top REDUCED principal components over every subject, (2, n, REDUCED), fitted on the
    training subjects (seed_stability.reduce)."""
    fit = np.arange(n_train)
    return {f"{S.side_of(k)}pc{REDUCED}_s{seed_of(k)}": S.reduce(np.concatenate(codes[k], axis=1), fit, REDUCED)
            for side in sides for k in arm(codes, side)}


def agreement_plan(labels):
    """Each wide seed predicts the other seeds' top 20 of its own arm; E512's and c512's seeds also predict each
    other's top 20 (described)."""
    plan = {}
    for side in WIDE:
        mine = arm(labels, side)
        for i in mine:
            plan[i] = [f"{side}pc{REDUCED}_s{seed_of(j)}" for j in mine if j != i]
    for x, y in CROSS:
        for i in arm(labels, x):
            plan[i] = plan.get(i, []) + [f"{y}pc{REDUCED}_s{seed_of(j)}" for j in arm(labels, y)]
    return {i: t for i, t in plan.items() if t}


def within(pairs, boots):
    """The within-arm pairs relabelled so both ends carry one side (stage 184's "w" relabelling of its 64-unit cell):
    (X_sI, Xpc20_sJ) -> (X_sI, X_sJ)."""
    wp, wb = {}, {}
    for (i, j), rec in pairs.items():
        side = S.side_of(i)
        if S.side_of(j) == f"{side}pc{REDUCED}":
            key = (i, f"{side}_s{seed_of(j)}")
            wp[key] = rec
            if (i, j) in boots:
                wb[key] = boots[(i, j)]
    return wp, wb


def cross_summary(pairs, x, y, readout="kernel"):
    vals = [S.view_mean(rec, readout) for (i, j), rec in pairs.items()
            if S.side_of(i) == x and S.side_of(j) == f"{y}pc{REDUCED}"]
    if not vals:
        return None
    return {"median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "pairs": len(vals)}


def participation(code, n_train):
    """Per view, the participation ratio (sum of eigenvalues squared over the sum of squares) of the code's units
    standardized on the training subjects (units that do not vary there dropped)."""
    out = []
    for v in range(code.shape[0]):
        x = code[v][:n_train]
        sd = x.std(0)
        x = (x[:, sd > 1e-12] - x[:, sd > 1e-12].mean(0)) / sd[sd > 1e-12]
        lam = np.clip(np.linalg.eigvalsh(x.T @ x / len(x)), 0, None)
        out.append(float(lam.sum() ** 2 / (lam**2).sum()))
    return out


def agreement(codes, n_train):
    labels = [k for k in codes if S.side_of(k) in WIDE]
    whole = {k: np.concatenate(codes[k], axis=1) for k in labels}
    n = next(iter(whole.values())).shape[1]
    allcodes = {**whole, **reduced_codes(codes, WIDE, n_train)}
    pairs, boots, _ = S.plan_pairs(allcodes, agreement_plan(labels), S.fold_list(n), S.counts_of(n), S.READOUTS,
                                   log=True)
    wp, wb = within(pairs, boots)
    cells = {f"{x}-{y}": S.comparison(wp, wb, x, y) for x, y in CELLS
             if len(arm(labels, x)) >= MIN_SEEDS and len(arm(labels, y)) >= MIN_SEEDS}
    cross = {f"{x}_to_{y}": cross_summary(pairs, x, y) for x, y in CROSS}
    pr = {k: participation(whole[k], n_train) for k in labels}
    return {"cells": cells, "cross": cross, "participation": pr}, S.flatten(pairs)


def memorised(codes, n_train):
    """Stage 188's measure per arm, each seed's own part against its own arm's other seeds: the wide arms on their top
    20 components, c20 (gate R_M) as stage 188 read it."""
    labels = M.fold_labels(n_train)
    red = reduced_codes(codes, MEMORISED, n_train)
    out = {}
    for side in (*MEMORISED, "c20"):
        if side == "c20":
            group = {seed_of(k): codes[k] for k in arm(codes, side)}
        else:
            group = {seed_of(k): (r[:, :n_train], r[:, n_train:])
                     for k, r in red.items() if S.side_of(k) == f"{side}pc{REDUCED}"}
        if len(group) >= MIN_SEEDS:
            t = time.time()
            out[side] = M.measure(group, labels)
            for seed, r in out[side].items():
                print(M.seed_line(f"{side} seed {seed}", r), flush=True)
            print(f"memorisation {side}: {time.time() - t:.0f} s", flush=True)
    return out


def score(out, root):
    codes, missing, (n_train, n_new) = load(paths(root))
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects", flush=True)
    units = {k: int(v[0].shape[2]) for k, v in codes.items()}
    result = {"subjects": {"train": n_train, "new": n_new}, "missing": missing, "loaded": sorted(codes),
              "units": units, "settings": {"reduced": REDUCED, "folds": S.FOLDS, "fold_seed": S.FOLD_SEED,
                                           "boot": S.BOOT, "boot_seed": S.BOOT_SEED}}
    result["memorisation"] = memorised(codes, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    result["agreement"], result["pairs"] = agreement(codes, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    print("SCORE written", out, flush=True)


# --- the rules (PC) -------------------------------------------------------------------------------------------------


def word_a(d, m=MARGIN):
    """Rule A's word for D = a(E512) - a(c512) with its interval."""
    if d["point"] >= m and d["lo"] > 0:
        return "agrees more"
    if abs(d["point"]) < m:
        return "no different"
    if d["point"] <= -m and d["hi"] < 0:
        return "agrees less"
    return "described"


def reading(word_rule_a, m_e, m_c):
    """The fix goes ahead, waits, or (anything else) is described and waits."""
    if word_rule_a == "agrees less":
        return "the fix waits", "E512 agrees less across seeds than c512"
    if m_e in ORDER and m_c in ORDER and ORDER[m_e] > ORDER[m_c]:
        return "the fix waits", f"E512 memorises more than c512 ({m_e} against {m_c})"
    if word_rule_a in ("agrees more", "no different") and m_e in ORDER and m_c in ORDER:
        return "the fix goes ahead", f"agreement {word_rule_a}; memorisation E512 {m_e}, c512 {m_c}"
    return "described; the fix waits", f"agreement {word_rule_a}; memorisation E512 {m_e}, c512 {m_c}"


def gates(sc):
    loaded = sc["loaded"]
    seeds = {side: len(arm(loaded, side)) for side in (*WIDE, *NARROW)}
    cells, mem = sc.get("agreement", {}).get("cells", {}), sc.get("memorisation", {})
    gate_t = {side: seeds[side] >= MIN_SEEDS for side in ("E512", "c512", "ae512")}
    cell = cells.get(GATE_CELL)
    got_rs = {side: (cell[key]["kernel"]["a"]["median"] if cell else None) for side, key in (("c64", "C"), ("ae64", "A"))}
    gate_rs = all(got_rs[s] is not None and abs(got_rs[s] - GATE_RS[s]) <= TOL for s in GATE_RS)
    rows = mem.get("c20", {})
    got_rm = {s: (rows[str(s)]["own"]["drop"] if str(s) in rows else None) for s in GATE_RM}
    gate_rm = all(got_rm[s] is not None and abs(got_rm[s] - GATE_RM[s]) <= TOL for s in GATE_RM)
    gate_a = M.gate_a(mem["ae512"], D_STAR) if "ae512" in mem else False
    return {"seeds": seeds, "T": gate_t, "R_S": gate_rs, "R_S_values": got_rs, "R_M": gate_rm, "R_M_values": got_rm,
            "A": gate_a}


def fmt(s):
    return f"{s['point']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def seed_text(side, rows):
    return "; ".join(f"s{seed} own {r['own']['train']:.3f} → {r['own']['new']:.3f} (drop {r['own']['drop']:+.3f}, "
                     f"share {r['memorised_share']:.2f}), whole new {r['whole']['new']:.3f}"
                     for seed, r in rows.items())


def rules(score_path, summary_path=None, json_path=None):
    sc = json.loads(Path(score_path).read_text())
    g = gates(sc)
    cells, mem = sc["agreement"]["cells"], sc["memorisation"]
    v = {"gates": g}
    lines = ["Stage 260, part S: E512's seed agreement and memorisation (rules in causal/stage260/NOTES.md)",
             f"subjects: {sc['subjects']}; missing exports: {sc['missing'] or 'none'}; seeds: {g['seeds']}",
             f"margin m {MARGIN} (stage 184's null); d* {D_STAR} (stage 188's)", "",
             f"gate T (at least two seeds): " + ", ".join(f"{s} {'passes' if ok else 'FAILS'}" for s, ok in g["T"].items()),
             f"gate R_S (stage 184's 64-unit top-20 a, within {TOL}): {'passes' if g['R_S'] else 'FAILS'} ("
             + ", ".join(f"{s} {'missing' if x is None else f'{x:.6f}'} (stage 184 {GATE_RS[s]})"
                         for s, x in g["R_S_values"].items()) + ")",
             f"gate R_M (stage 188's 20-unit own-part drops, within {TOL}): {'passes' if g['R_M'] else 'FAILS'} ("
             + ", ".join(f"s{s} {'missing' if x is None else f'{x:.6f}'} (stage 188 {GATE_RM[s]})"
                         for s, x in g["R_M_values"].items()) + ")",
             f"gate A (ae512's own part drops by d* in at most one seed): {'passes' if g['A'] else 'FAILS'}", ""]
    read = all(g["T"].values()) and g["R_S"] and g["R_M"] and RULE_CELL in cells
    if not read:
        lines.append("NOT READ: a gate fails")
        v["reading"] = "not read (a gate fails)"
    else:
        d = cells[RULE_CELL]["D"]
        wa = word_a(d)
        a_e, a_c = (cells[RULE_CELL][k]["kernel"]["a"]["median"] for k in ("C", "A"))
        lines.append(f"RULE A: D = a(E512) − a(c512) = {fmt(d)} → {wa.upper()} (a E512 {a_e:.3f}, c512 {a_c:.3f})")
        if g["A"]:
            m_e = M.verdict_m(mem["E512"], D_STAR) if "E512" in mem else "missing"
            m_c = M.verdict_m(mem["c512"], D_STAR) if "c512" in mem else "missing"
        else:
            m_e = m_c = "unresolved"
        lines.append(f"RULE M: E512 {m_e.upper()}; c512 {m_c.upper()}")
        for side in ("E512", "c512"):
            if side in mem:
                lines.append(f"   {side}: {seed_text(side, mem[side])}")
        word, why = reading(wa, m_e, m_c)
        lines += ["", f"READING: {word.upper()} ({why})"]
        v.update({"rule_a": {"word": wa, "D": d, "a_E512": a_e, "a_c512": a_c}, "rule_m": {"E512": m_e, "c512": m_c},
                  "reading": word, "why": why})
    lines += ["", "described:"]
    for key, cell in cells.items():
        x, y = key.split("-")
        lines.append(f"   {key}: a {x} {cell['C']['kernel']['a']['median']:.3f} ({cell['C']['kernel']['a']['min']:.3f}–"
                     f"{cell['C']['kernel']['a']['max']:.3f}), {y} {cell['A']['kernel']['a']['median']:.3f}; D {fmt(cell['D'])};"
                     f" P {cell['C']['kernel']['P']['median']:.3f} vs {cell['A']['kernel']['P']['median']:.3f}")
    for key, c in sc["agreement"]["cross"].items():
        if c:
            lines.append(f"   cross-arm a, {key.replace('_to_', ' → ')} top 20: median {c['median']:.3f} "
                         f"({c['min']:.3f}–{c['max']:.3f}, {c['pairs']} pairs)")
    pr = sc["agreement"]["participation"]
    for side in WIDE:
        vals = [np.mean(pr[k]) for k in arm(pr, side)]
        if vals:
            lines.append(f"   participation ratio, {side} ({sc['units'][arm(pr, side)[0]]} units): "
                         + ", ".join(f"{x:.1f}" for x in vals))
    for side in ("ae512", "P512", "c20"):
        if side in mem:
            lines.append(f"   memorisation {side}: {seed_text(side, mem[side])}")
            if side != "c20":
                lines.append(f"      stage 188's words: {M.verdict_m(mem[side], D_STAR)}")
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
    s.add_argument("--adni", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--summary")
    r.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.adni)
    else:
        rules(a.score, a.summary, a.json)


if __name__ == "__main__":
    main()
