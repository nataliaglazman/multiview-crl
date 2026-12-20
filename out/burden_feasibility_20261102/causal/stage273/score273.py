"""Stage 273 (rules in causal/stage273/NOTES.md, written 19 Dec before this code or any run): does C's
higher-resolution feature extractor improve the spatial encoder on the scan alone? Arm H is stage 267 R's job (E512 on
the scan alone) with C's backbone, its map averaged to 6^3, in place of E's four convolutions; it is read against R.

  python score273.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster, CPU
  python score273.py rules SCORE --finals TXT [--summary TXT] [--json JSON]                           # PC

The measures are stage 267's, unchanged (stage 260 part S's memorisation and agreement, stage 251's anatomy):
  - memorisation: stage 188's measure (stage 222's memorisation.py ae0cecd5ed06) on each 512-unit code's top 20 principal
    components fitted on the training people (seeds260.reduced_codes);
  - seed agreement: stage 184's top-20 a (stage 222's seed_stability.py daf32adad324) as part S read it;
  - anatomy: stage 187's FreeSurfer readout through stage 251's anatomy() calls; held-out M.

Run with PYTHONPATH=<stage260>:<stage222>:<stage251>:<stage187>[:<stage90>]:<stage root>:<stage273>:<shim>:.
Everything written is an aggregate over people. Stage 267's score267.py, adapted.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
ARM, REF = "H", "R"
H_RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s{}"
R_RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{}"
E512_RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{}"
CODES = {  # side -> export, relative to the cluster checkout's adni/ folder
    "H": f"stage273/exports/{H_RUN}.npz",
    "R": f"stage267/exports/{R_RUN}.npz",
    "E512": f"stage251/exports/{E512_RUN}.npz",  # described
    "ae512": "stage175/ae96_u512_s{}/trained.npz",  # gate A
    "H_10k": f"stage273/exports_10k/{H_RUN}_step10k.npz",  # described
    "R_10k": f"stage267/exports_10k/{R_RUN}_step10k.npz",  # described
}
MEMORISED = ("H", "R", "E512", "ae512", "H_10k", "R_10k")
AGREEING = ("H", "R", "E512")  # the within-arm top-20 a
CELLS = ((ARM, REF), ("H", "E512"), ("R", "E512"))  # D = a(first) - a(second); the first is rule S's
CROSS = (("H", "R"), ("R", "H"))  # described
ANATOMY = ("H", "R", "E512", "H_10k", "R_10k")
DIFFS = ((ARM, REF), ("H", "E512"), ("R", "E512"), ("H_10k", "R_10k"))  # the first is rule A's
TABLES = ("whole", "own")
REDUCED = 20
D_STAR = 0.027  # stage 188's family-wise null drop
MARGIN_B = 0.08  # stage 188's simulation, as stages 189, 201, 205, 266 and 267 used it
MARGIN_S = 0.03  # stage 184's null at n = 1,552 with three seeds per arm
COST, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # stage 187's margins
TOL = 0.002
GATE_RM = {42: 0.273788, 1: 0.309993, 2: 0.304695}  # stage 267: R's own-part drops
GATE_RS = 0.965500  # stage 267: R's median top-20 a (its R-E512 cell)
GATE_RA = {"whole": 0.276294, "own": 0.230751}  # stage 267: R's held-out M
MIN_SEEDS = 2
GATE_L = 0.5
LAST, FIRST = 20000, 50


def seed_of(label):
    return int(label.rsplit("_s", 1)[1])


def side_of(label):
    return label.rsplit("_s", 1)[0]


def labels_of(labels, side):
    return [k for k in labels if side_of(k) == side]


def paths(root):
    root = Path(root)
    return {f"{side}_s{s}": root / CODES[side].format(s) for side in CODES for s in SEEDS}


# --- memorisation and agreement (cluster) ----------------------------------------------------------------------------


def memorised(codes, n_train):
    """Stage 188's measure per side on its top 20 components, each seed's own part against its own side's other seeds
    (stage 267's memorised(), with this stage's sides)."""
    import memorisation as M
    import seeds260

    labels = M.fold_labels(n_train)
    sides = [s for s in MEMORISED if labels_of(codes, s)]
    red = seeds260.reduced_codes(codes, sides, n_train)
    out = {}
    for side in sides:
        rows = {seed_of(k): r for k, r in red.items() if side_of(k) == f"{side}pc{REDUCED}"}
        if len(rows) < MIN_SEEDS:
            continue
        t = time.time()
        out[side] = M.measure({s: (r[:, :n_train], r[:, n_train:]) for s, r in rows.items()}, labels)
        for seed, r in out[side].items():
            print(M.seed_line(f"{side} seed {seed}", r), flush=True)
        print(f"memorisation {side}: {time.time() - t:.0f} s", flush=True)
    return out


def agreement_plan(labels):
    """Each seed of every AGREEING side predicts the other seeds' top 20 of its own side; H's seeds and R's also predict
    each other's top 20 (described)."""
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

    found = paths(a.adni)
    present = {k: p for k, p in found.items() if p.exists()}
    missing = sorted(k for k in found if k not in present)
    codes, absent, (n_train, n_new) = seeds260.load(present)
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new people", flush=True)
    result = {"loaded": sorted(codes), "missing": missing, "subjects": {"train": n_train, "new": n_new},
              "units": {k: int(v[0].shape[2]) for k, v in codes.items()}}
    result["memorisation"] = memorised(codes, n_train)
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
    """Rule A on one table, held out: d = M(H) - M(R) with its interval."""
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


def reading(a_words, b_word, s_word):
    """The reading (NOTES.md, fixed before results): (word, costs named)."""
    words = list(a_words.values())
    gains, costs_a = "gains anatomy" in words, "costs anatomy" in words
    costs = (["memorisation (more)"] if b_word == "more memorisation" else []) + (
        ["seed agreement (less)"] if s_word == "agrees less" else [])
    if gains and not costs_a:
        return ("more anatomy, at a cost", costs) if costs else ("better", [])
    if costs_a and not gains:
        return "worse", []
    if all(w == "level" for w in words):
        return "no better", []
    return "unresolved", []


ANSWERS = {
    "better": "C's extractor improves the spatial encoder on the scan: its finer map holds anatomy that E's encoder "
              "loses, read end to end",
    "more anatomy, at a cost": "C's extractor reads more anatomy, at a cost",
    "no better": "C's extractor adds no anatomy over E's encoder on the scan",
    "worse": "E's encoder reads more anatomy than C's extractor on the scan",
    "unresolved": "not decided at three seeds",
}


def gate_l(finals, loaded):
    """Per H seed trained and loaded: the training InfoNCE's 50-step average at step 20,000 at most half its step-50
    value."""
    out = {}
    for s in SEEDS:
        if f"{ARM}_s{s}" not in loaded:
            continue
        rec = finals.get(H_RUN.format(s), {})
        first = rec.get(FIRST, {}).get("train", {}).get("global")
        last = rec.get(LAST, {}).get("train", {}).get("global")
        out[f"{ARM}_s{s}"] = {"first": first, "last": last, "gpu": rec.get("gpu"),
                              "passes": first is not None and last is not None and last <= GATE_L * first}
    return out


def gates(sc, finals):
    import memorisation as M

    mem, cells = sc.get("memorisation", {}), sc.get("agreement", {}).get("cells", {})
    an = sc.get("anatomy", {})
    gl = gate_l(finals, sc["loaded"])
    kept = {ARM: [s for s in SEEDS if f"{ARM}_s{s}" in sc["loaded"] and gl.get(f"{ARM}_s{s}", {}).get("passes")],
            REF: [s for s in SEEDS if f"{REF}_s{s}" in sc["loaded"]]}
    t = {ARM: len(kept[ARM]) >= MIN_SEEDS, REF: len(kept[REF]) == len(SEEDS)}
    got_rm = {s: mem.get(REF, {}).get(str(s), {}).get("own", {}).get("drop") for s in GATE_RM}
    rm = all(v is not None and abs(v - GATE_RM[s]) <= TOL for s, v in got_rm.items())
    cell = cells.get(f"{ARM}-{REF}") or cells.get(f"{REF}-E512")
    got_rs = None if cell is None else cell["A" if f"{ARM}-{REF}" in cells else "C"]["kernel"]["a"]["median"]
    rs = got_rs is not None and abs(got_rs - GATE_RS) <= TOL
    got_ra = {tb: an.get(tb, {}).get("M", {}).get(REF, {}).get("heldout", {}).get("point") for tb in TABLES}
    ra = all(v is not None and abs(v - GATE_RA[tb]) <= TOL for tb, v in got_ra.items())
    ga = M.gate_a(mem["ae512"], D_STAR) if "ae512" in mem else False
    return {"T": t, "kept": kept, "L": gl, "R_M": rm, "R_M_values": got_rm, "R_S": rs, "R_S_value": got_rs,
            "R_A": ra, "R_A_values": got_ra, "A": ga}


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


def read_arm(g, mem, cells, an):
    """Rules M, B, A and S for H against R, with the reading and the answer."""
    import memorisation as M

    seeds = g["kept"][ARM]
    rows = kept_rows(mem[ARM], seeds)
    m_word = M.verdict_m(rows, D_STAR) if g["A"] else "unresolved"
    ref_drop, arm_drop = median_drop(mem[REF]), median_drop(rows)
    delta_b = ref_drop - arm_drop
    b_word = word_b(delta_b)
    a_d = {tb: an[tb]["diffs"][f"{ARM}-{REF}"]["heldout"] for tb in TABLES}
    a_words = {tb: word_a(d) for tb, d in a_d.items()}
    cell = cells[f"{ARM}-{REF}"]
    s_word = word_s(cell["D"])
    r, named = reading(a_words, b_word, s_word)
    return {"seeds": seeds, "rule_m": m_word, "ref_drop": ref_drop, "arm_drop": arm_drop, "delta_b": delta_b,
            "rule_b": b_word, "rule_a": a_words, "a": a_d, "rule_s": s_word, "s": cell["D"],
            "a_arm": cell["C"]["kernel"]["a"]["median"], "a_ref": cell["A"]["kernel"]["a"]["median"],
            "reading": r, "named": named, "answer": ANSWERS[r], "rows": rows}


def rules(score_path, finals_path, summary_path=None, json_path=None):
    import memorisation as M
    import score251

    sc = json.loads(Path(score_path).read_text())
    finals = score251.finals_of(Path(finals_path).read_text())
    g = gates(sc, finals)
    mem, cells, an = sc["memorisation"], sc["agreement"]["cells"], sc["anatomy"]
    v = {"gates": g, "arm": None, "answer": None}
    rs_text = "missing" if g["R_S_value"] is None else f"{g['R_S_value']:.6f}"
    lines = ["Stage 273: does C's feature extractor improve the spatial encoder on the scan alone? (rules in "
             "causal/stage273/NOTES.md)",
             f"people: {sc['subjects']}; missing exports: {sc['missing'] or 'none'}",
             f"d* {D_STAR} (stage 188); rule B margin {MARGIN_B}; rule S margin {MARGIN_S}; rule A margins {COST} / "
             f"{LEVEL} (stage 187)", ""]
    for key, r in g["L"].items():
        lines.append(f"gate L {key}: training InfoNCE {r['first']} → {r['last']} "
                     f"{'passes' if r['passes'] else 'FAILS'}; gpu {r['gpu']}")
    lines += [
        f"gate T (at least two H seeds with gate L passed; R's three seeds): "
        + ", ".join(f"{x} {'passes' if ok else 'FAILS'} ({len(g['kept'][x])})" for x, ok in g["T"].items()),
        f"gate R_M (R's own-part drops, stage 267, within {TOL}): {'passes' if g['R_M'] else 'FAILS'} ("
        + ", ".join(f"s{s} {'missing' if x is None else f'{x:.6f}'} ({GATE_RM[s]})" for s, x in g["R_M_values"].items())
        + ")",
        f"gate R_S (R's top-20 a, stage 267 {GATE_RS}): {'passes' if g['R_S'] else 'FAILS'} ({rs_text})",
        f"gate R_A (R's held-out M, stage 267): {'passes' if g['R_A'] else 'FAILS'} ("
        + ", ".join(f"{tb} {'missing' if x is None else f'{x:.6f}'} ({GATE_RA[tb]})" for tb, x in g["R_A_values"].items())
        + ")",
        f"gate A (ae512's own part drops by d* in at most one seed): {'passes' if g['A'] else 'FAILS'}", ""]
    read = g["R_M"] and g["R_S"] and g["R_A"] and g["T"][REF] and g["T"][ARM]
    if not read:
        lines.append("NOT READ: gate R or T fails")
        v["answer"] = "not read (a gate fails)"
    else:
        r = read_arm(g, mem, cells, an)
        two = len(r["seeds"]) == 2
        lines += [
            f"ARM H (C's map averaged to 6^3, the scan alone) against R (stage 267, E's encoder on the scan alone)"
            f"{' (two seeds: the seed condition has probability 1/10)' if two else ''}:",
            f"   rule M: {r['rule_m'].upper()}  ({seed_text(r['rows'])})",
            f"   rule B: Δ_B = {r['ref_drop']:.3f} − {r['arm_drop']:.3f} = {r['delta_b']:+.3f} → {r['rule_b'].upper()}",
            *[f"   rule A ({tb}, held out): Δ_A = {fmt(r['a'][tb])} → {r['rule_a'][tb].upper()}" for tb in TABLES],
            f"   rule S: D = a(H) − a(R) = {fmt(r['s'])} → {r['rule_s'].upper()} (a {r['a_arm']:.3f} against "
            f"{r['a_ref']:.3f})",
            f"   READING: {r['reading'].upper()}" + (f" ({', '.join(r['named'])})" if r["named"] else ""),
            f"   ANSWER: {r['answer'].upper()}" + (f" (costs: {', '.join(r['named'])})" if r["named"] else ""), ""]
        v["arm"] = {k: val for k, val in r.items() if k != "rows"}
        v["answer"] = r["answer"]
    lines += ["", "described:"]
    for side in MEMORISED:
        if side in mem:
            lines.append(f"   memorisation {side} ({M.verdict_m(mem[side], D_STAR)}; median drop "
                         f"{median_drop(mem[side]):.3f}): {seed_text(mem[side])}")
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
    for run, rec in sorted(finals.items()):
        for step in (10000, LAST):
            last = rec.get(step, {})
            if "top1_new" in last or "train" in last:
                lines.append(f"   {run} step {step}: training terms {json.dumps(last.get('train', {}))}, top-1 new "
                             f"{last.get('top1_new')} (training {last.get('top1_train')}), held-out InfoNCE "
                             f"{last.get('heldout')}; gpu {rec.get('gpu')}")
    if read:
        lines += ["", f"ANSWER: {v['answer'].upper()}"]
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
    r.add_argument("--summary")
    r.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.finals, a.summary, a.json)


if __name__ == "__main__":
    main()
