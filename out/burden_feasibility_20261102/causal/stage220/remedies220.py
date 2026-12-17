"""Stage 220 (rules in causal/stage220/NOTES.md, written 15 Dec before this code or any run): cross-view reconstruction
(X: each view's code rebuilds the other view's scan) and stage 131's recipe retrained on V100s (CV), against CV; stage
206's R against CV; described: CV against stage 131's C (the GPU), W against CV. Stage 205's remedies.py with the arms
and comparisons changed and rule V added; its measures, modules and settings are unchanged.

  python remedies220.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster, CPU
  python remedies220.py rules SCORE --sim188 SIM --sim184 SIM --score188 SCORE --s187 SCORE [--finals TXT] [--summary TXT]

Run with PYTHONPATH=<stage220>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

import batches as B
import memorisation as M
import seed_stability as S

SEEDS = (42, 1, 2)
RUNS = {"C": "adni_n4_96_codebatch_predict1_c20_20k_j3_s{}",  # stage 131, A100
        "CV": "adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s{}",  # stage 220: stage 131's recipe on V100s
        "W": "adni_n4_96_codebatch_predict1_c20_20k_j3_wd01_s{}",  # stage 205: --weight-decay 0.1
        "R": "adni_n4_96_codebatch_predict1_c20_20k_j3_recon_s{}",  # stage 206: --recon-weight auto
        "X": "adni_n4_96_codebatch_predict1_c20_20k_j3_xrecon_s{}"}  # stage 220: --recon-target other
ARMS = ("C", "CV", "W", "R", "X")
EXPORTS = {"CV": "stage220", "W": "stage205", "R": "stage206", "X": "stage220"}
RULED = (("X", "CV"), ("R", "CV"))  # read by the rules
DESCRIBED = (("CV", "C"), ("W", "CV"))
COMPARISONS = RULED + DESCRIBED
NEW = ("CV", "X")  # this stage's arms: gate T
NAMES = {"X": "cross-view reconstruction (each view's code rebuilds the other view's scan)",
         "R": "stage 206's reconstruction (each view's code rebuilds its own scan)",
         "CV": "stage 131's recipe on V100s", "W": "stage 205's weight decay 0.1", "C": "stage 131's codes (A100)"}
GATE_G = 0.005  # C's recomputed own-part drops against stage 188's
GATE_A = 0.002  # C's M against stage 187's c20 (stage 187's replica tolerance)
MIN_SEEDS = 2  # gate T
M_B = 0.08  # B (described): stage 188's simulation, two equally memorising arms of three seeds
M_V = 0.03  # rule V
SHIFT, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # rule A: stage 187's rules J and L
SEED = 181  # stage 181's resamples, as stage 187
RECON = re.compile(r"\brecon ([0-9.]+)")


def key(x, ref):
    return f"{x}-{ref}"


def paths(root):
    """label -> export: C (stage 131), CV and X (this stage), W (stage 205), R (stage 206), and stage 175's 64-unit
    autoencoders (described)."""
    root = Path(root)
    out = {f"C_s{s}": root / "stage131" / "exports" / f"{RUNS['C'].format(s)}.npz" for s in SEEDS}
    for x, stage in EXPORTS.items():
        out.update({f"{x}_s{s}": root / stage / "exports" / f"{RUNS[x].format(s)}.npz" for s in SEEDS})
    out.update({f"AE_s{s}": root / "stage175" / f"ae96_u64_s{s}" / "trained.npz" for s in SEEDS})
    return out


def arm(codes, side):
    return [k for k in codes if S.side_of(k) == side]


def memorised(codes, n_train):
    """Stage 188's measure for each arm with at least two seeds, each seed's own part against its own arm's seeds."""
    labels = M.fold_labels(n_train)
    out = {}
    for side in ARMS:
        group = {int(k.split("_s")[1]): codes[k] for k in arm(codes, side)}
        if len(group) >= MIN_SEEDS:
            t = time.time()
            out[side] = M.measure(group, labels)
            for seed, r in out[side].items():
                print(M.seed_line(f"{side} seed {seed}", r), flush=True)
            print(f"memorisation {side}: {time.time() - t:.0f} s", flush=True)
    return out


def plan_of(labels):
    """Every ordered pair within each arm; each autoencoder onto every contrastive code (described)."""
    side = {s: [k for k in labels if S.side_of(k) == s] for s in (*ARMS, "AE")}
    plan = {i: [j for j in side[s] if j != i] for s in ARMS for i in side[s]}
    for i in side["AE"]:
        plan[i] = [j for s in ARMS for j in side[s]]
    return {i: t for i, t in plan.items() if t}


def agreement(codes):
    """Stage 184's a over all subjects for every planned pair; one cell per comparison (arm against its reference)."""
    whole = {k: np.concatenate(v, axis=1) for k, v in codes.items()}
    n = next(iter(whole.values())).shape[1]
    pairs, boots, _ = S.plan_pairs(whole, plan_of(list(whole)), S.fold_list(n), S.counts_of(n), S.READOUTS, log=True)
    cells = {key(x, ref): S.comparison(pairs, boots, x, ref) for x, ref in COMPARISONS
             if len(arm(codes, x)) >= MIN_SEEDS and len(arm(codes, ref)) >= MIN_SEEDS}
    described = {}
    for x in ARMS:
        described[f"AE_to_{x}"] = B.summary_of(pairs, lambda i: S.side_of(i) == "AE", lambda j, x=x: S.side_of(j) == x)
        described[f"AE_to_{x}_linear"] = B.summary_of(pairs, lambda i: S.side_of(i) == "AE",
                                                      lambda j, x=x: S.side_of(j) == x, "linear")
    return cells, described, S.flatten(pairs)


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def arm_stats(r2, boot, r2h, booth, readable):
    """M per arm (width.per_measure: per measure the seeds' median of the view-averaged R2, then the mean over the
    readable measures), over all subjects and the held-out subjects; each comparison's paired difference."""
    import width as W

    out = {"readable": int(readable.sum()), "M": {}, "delta": {}}
    per = {}
    for x in ARMS:
        labs = [f"{x}_s{s}" for s in SEEDS if f"{x}_s{s}" in r2]
        if not labs:
            continue
        per[x] = (W.per_measure(r2, boot, labs), W.per_measure(r2h, booth, labs))
        (p, s), (q, t) = per[x]
        out["M"][x] = {"seeds": len(labs), "all": summary(p[readable].mean(), s[:, readable].mean(1)),
                       "heldout": summary(q[readable].mean(), t[:, readable].mean(1))}
    for x, ref in COMPARISONS:
        if x in per and ref in per:
            blk = {}
            for i, part in enumerate(("all", "heldout")):
                d, ds = per[x][i][0] - per[ref][i][0], per[x][i][1] - per[ref][i][1]
                blk[part] = summary(d[readable].mean(), ds[:, readable].mean(1))
            out["delta"][key(x, ref)] = blk
    return out


def anatomy(codes, a):
    """Stage 187's readout (cross-fitted K' over the subjects with FreeSurfer anchors) for every contrastive code."""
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
    folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=SEED), A.boot_indices(n - n_tr, seed=SEED)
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


def score(out, a):
    found = paths(a.adni)
    codes, missing, (n_train, n_new) = B.load(found)
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects", flush=True)
    result = {"subjects": {"train": n_train, "new": n_new}, "missing": missing, "loaded": sorted(codes)}
    result["memorisation"] = memorised({k: v for k, v in codes.items() if S.side_of(k) != "AE"}, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    cells, described, pairs = agreement(codes)
    result["agreement"] = {"cells": cells, "described": described}
    result["pairs"] = pairs
    Path(out).write_text(json.dumps(result, indent=1))
    for k, cell in cells.items():
        print(f"agreement cell {k}: D {cell['D']}", flush=True)
    result["anatomy"] = anatomy({k: str(found[k]) for k in codes if S.side_of(k) != "AE"}, a)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def verdict_b(drops_ref, drops_x, margin=M_B):
    delta = float(np.median(drops_ref) - np.median(drops_x))
    if delta >= margin:
        return "less memorisation", delta
    if delta <= -margin:
        return "more memorisation", delta
    return "no difference", delta


def verdict_s(d, margin):
    if abs(d["point"]) < margin:
        return "no difference beyond seed noise"
    if d["point"] >= margin and d["lo"] > 0:
        return "agree more"
    if d["point"] <= -margin and d["hi"] < 0:
        return "agree less"
    return "unresolved"


def verdict_a(d):
    if d["point"] <= -SHIFT and d["hi"] < 0:
        return "costs anatomy"
    if d["point"] >= SHIFT and d["lo"] > 0:
        return "gains anatomy"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "level"
    return "unresolved"


def verdict_v(delta, margin=M_V):
    if delta <= -margin:
        return "matches less"
    if delta >= margin:
        return "matches more"
    return "level"


def match_new(rows):
    """An arm's median whole-code T1-FLAIR agreement on new subjects (stage 188's measure), over its seeds."""
    return float(np.median([r["whole"]["new"] for r in rows.values()]))


def reading(s, a, f, v, x):
    """Stage 220's reading (NOTES.md): for X (rules S, A, F, V) and for R against CV (S, A, F; V described)."""
    keeps = a in ("level", "gains anatomy") and f in ("level", "gains anatomy")
    costs = "costs anatomy" in (a, f)
    if x == "R":
        if s == "agree more" and keeps:
            return "R's reading holds on the same GPUs"
        if s == "no difference beyond seed noise":
            return "R's gain was the GPU"
        return f"described as it comes (S {s}; A {a}; F {f}; V {v})"
    if costs:
        return "costs anatomy"
    if s == "agree more" and v in ("level", "matches more") and keeps:
        return "the clean version"
    if s == "agree more" and v == "matches less":
        return "scan-specific, like R"
    if s in ("no difference beyond seed noise", "agree less") and v in ("level", "matches more") and keeps:
        return "the anchor alone does not steady the code"
    return f"described as it comes (S {s}; A {a}; F {f}; V {v})"


def gates(sc, ref188, s187):
    c = sc["memorisation"].get("C", {})
    gaps = {s: abs(c[s]["own"]["drop"] - ref188[s]["own"]["drop"]) for s in ref188 if s in c}
    g = len(gaps) == len(SEEDS) and max(gaps.values()) <= GATE_G
    an = sc.get("anatomy", {})
    agaps = {part: abs(an[part]["M"]["C"]["all"]["point"] - s187[part]["M"]["c20"]["point"])
             for part in ("whole", "own") if part in an and "C" in an[part]["M"]}
    a = len(agaps) == 2 and max(agaps.values()) <= GATE_A
    t = {x: len(sc["memorisation"].get(x, {})) >= MIN_SEEDS
         and an.get("whole", {}).get("M", {}).get(x, {}).get("seeds", 0) >= MIN_SEEDS for x in ARMS}
    return {"G": g, "A": a, "T": t}, {"G": gaps, "A": agaps}


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def compare_block(sc, x, ref, margin):
    """Every rule's value and verdict for x against ref, or None when either arm lacks two seeds."""
    k = key(x, ref)
    mem, an, cells = sc["memorisation"], sc.get("anatomy", {}), sc["agreement"]["cells"]
    if k not in cells or x not in mem or ref not in mem or k not in an.get("whole", {}).get("delta", {}):
        return None
    da, df = an["whole"]["delta"][k]["all"], an["own"]["delta"][k]["all"]
    b, delta_b = verdict_b([r["own"]["drop"] for r in mem[ref].values()], [r["own"]["drop"] for r in mem[x].values()])
    delta_v = match_new(mem[x]) - match_new(mem[ref])
    return {"S": verdict_s(cells[k]["D"], margin), "D": cells[k]["D"], "A": verdict_a(da), "delta_A": da,
            "F": verdict_a(df), "delta_F": df, "V": verdict_v(delta_v), "delta_V": delta_v,
            "match_new": {x: match_new(mem[x]), ref: match_new(mem[ref])}, "B": b, "delta_B": delta_b}


def block_lines(x, ref, blk, sc):
    an, cell = sc["anatomy"], sc["agreement"]["cells"][key(x, ref)]
    return [f"   RULE S: {blk['S']} (D = {x}'s median a − {ref}'s = {fmt(blk['D'])}); a K′: {x} {B.fmt_arm(cell['C'])}; "
            f"{ref} {B.fmt_arm(cell['A'])}",
            f"   RULE A: {blk['A']} (Δ_A, whole table, all subjects = {fmt(blk['delta_A'])}); M {x} "
            f"{an['whole']['M'][x]['all']['point']:.3f}, {ref} {an['whole']['M'][ref]['all']['point']:.3f}",
            f"   RULE F: {blk['F']} (Δ_F, the measures' own parts, all subjects = {fmt(blk['delta_F'])}); M {x} "
            f"{an['own']['M'][x]['all']['point']:.3f}, {ref} {an['own']['M'][ref]['all']['point']:.3f}",
            f"   RULE V: {blk['V']} (Δ_V = {blk['delta_V']:+.3f}; whole-code T1–FLAIR agreement, new subjects: {x} "
            f"{blk['match_new'][x]:.3f}, {ref} {blk['match_new'][ref]:.3f})",
            f"   B (described): {blk['B']} (Δ_B = {ref}'s median own-part drop − {x}'s = {blk['delta_B']:+.3f})"]


def rules(score_path, sim188_path, sim184_path, score188_path, s187_path, finals_path=None, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    d_star = M.d_star(json.loads(Path(sim188_path).read_text()))
    margin = S.null_margin(json.loads(Path(sim184_path).read_text()))["adni"]["margin"]
    ref188 = json.loads(Path(score188_path).read_text())["groups"]["contrastive_2mm"]["seeds"]
    s187 = json.loads(Path(s187_path).read_text())
    g, detail = gates(sc, ref188, s187)
    mem, an = sc["memorisation"], sc.get("anatomy", {})
    lines = ["Stage 220: cross-view reconstruction (X) and stage 206's R against stage 131's recipe on V100s (CV) "
             "(rules in causal/stage220/NOTES.md)",
             f"subjects: {sc['subjects']}; missing exports: {sc['missing'] or 'none'}",
             f"d* (stage 188) {d_star:.3f}; margin for D (stage 184) {margin:.3f}; rule V {M_V}; m_B (described) {M_B}; "
             f"rule A {SHIFT}/{LEVEL}/{LEVEL_INTERVAL}", "",
             f"gate G (C's drops against stage 188's, within {GATE_G}): {'passes' if g['G'] else 'FAILS'} "
             f"({', '.join(f's{k} {v:.4f}' for k, v in detail['G'].items())})",
             f"gate A (C's M against stage 187's c20, within {GATE_A}): {'passes' if g['A'] else 'FAILS'} "
             f"({', '.join(f'{k} {v:.4f}' for k, v in detail['A'].items())})",
             "gate T (at least two seeds): " + ", ".join(f"{x} {'passes' if ok else 'FAILS'}" for x, ok in g["T"].items())]
    v = {"gate_G": g["G"], "gate_A": g["A"], "gate_T": g["T"]}
    for side in ARMS:
        for seed, row in mem.get(side, {}).items():
            lines.append("   " + M.seed_line(f"{side} seed {seed}", row))
    for x, ref in RULED:
        lines.append("")
        blk = compare_block(sc, x, ref, margin) if (g["G"] and g["A"] and g["T"][x] and g["T"][ref]) else None
        if blk is None:
            v[x] = {"reading": "not read (a gate fails)"}
            lines.append(f"{x} AGAINST {ref} ({NAMES[x]}): NOT READ (a gate fails)")
            continue
        blk["reading"] = reading(blk["S"], blk["A"], blk["F"], blk["V"], x)
        v[x] = blk
        lines += [f"{x} AGAINST {ref} ({NAMES[x]}): {blk['reading'].upper()}"] + block_lines(x, ref, blk, sc)
    lines += ["", "described:"]
    for x, ref in DESCRIBED:
        blk = compare_block(sc, x, ref, margin)
        if blk is not None:
            v[f"{x}-{ref}"] = blk
            lines += [f"   {x} against {ref} ({NAMES[x]} against {NAMES[ref]}):"] + ["   " + s for s in
                                                                                    block_lines(x, ref, blk, sc)]
    for part in ("whole", "own"):
        if part in an:
            lines.append(f"   M, {part} ({an[part]['readable']} measures): " + "; ".join(
                f"{x} all {m['all']['point']:.3f}, held-out {m['heldout']['point']:.3f}" for x, m in an[part]["M"].items())
                + " | Δ: " + "; ".join(f"{k} all {fmt(d['all'])}, held-out {fmt(d['heldout'])}"
                                      for k, d in an[part]["delta"].items()))
    for side in ARMS:
        rows = mem.get(side, {})
        if rows:
            lines.append(f"   {side}: own part training → new " + ", ".join(
                f"{r['own']['train']:.2f} → {r['own']['new']:.2f}" for r in rows.values()) + "; whole code "
                + ", ".join(f"{r['whole']['train']:.2f} → {r['whole']['new']:.2f}" for r in rows.values())
                + f"; rule M alone {M.verdict_m(rows, d_star)}")
    for x in ARMS:
        cells = [v_[view]["kernel"] for k, v_ in sc.get("pairs", {}).items()
                 if S.side_of(k.split(" -> ")[0]) == x and S.side_of(k.split(" -> ")[1]) == x for view in ("T1", "FLAIR")]
        if cells:
            spec = np.median(np.array([c["spectrum"] for c in cells]), 0)
            lines.append(f"   {x}: seed agreement weighted by variance (P, kernel) {np.median([c['P'] for c in cells]):.3f}; "
                         "per direction (median, strongest first) " + " ".join(f"{s:.2f}" for s in spec))
    dsc = sc["agreement"]["described"]
    lines.append("   64-unit autoencoders predicting each arm (a, kernel | ridge): " + "; ".join(
        f"{x} {B.fmt(dsc[f'AE_to_{x}'])} | {B.fmt(dsc[f'AE_to_{x}_linear'])}" for x in ARMS if f"AE_to_{x}" in dsc))
    if finals_path and Path(finals_path).exists():
        text = Path(finals_path).read_text()
        recon = {}
        for line in text.splitlines():
            if ": " in line and RECON.search(line):
                recon[line.split(": ", 1)[0]] = float(RECON.search(line)[1])
        lines.append("   step 20,000 (top-1 new / training subjects, held-out loss, training loss; R's and X's training "
                     "loss include the reconstruction term; recon: the reconstruction loss):")
        for run, rec in B.finals_of(text).items():
            lines.append(f"      {run}: {rec.get('new', float('nan')):.3f} / {rec.get('train', float('nan')):.3f}, "
                         f"{rec.get('heldout', float('nan')):.3f}, {rec.get('loss', float('nan')):.3f}"
                         + (f"; recon {recon[run]:.3f}" if run in recon else ""))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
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
    for name in ("sim188", "sim184", "score188", "s187"):
        r.add_argument(f"--{name}", required=True)
    r.add_argument("--finals")
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.sim188, a.sim184, a.score188, a.s187, a.finals, a.summary)


if __name__ == "__main__":
    main()
