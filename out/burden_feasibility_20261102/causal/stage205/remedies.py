"""Stages 205 and 206 (rules in causal/stage205/NOTES.md and causal/stage206/NOTES.md, written 14 Dec before this code
or any run): a smaller backbone (N), stronger weight decay (W) and dropout in the head (D), stage 205, and a
reconstruction term (R), stage 206, each on stage 131's 2 mm 20-unit recipe, against stage 131's codes (C).
Stage 202's remedies.py with the arms changed and each stage's reading; rules S, A, F and B and the gates are stage
202's, and B is a rule here. One scoring job serves both stages.

  python remedies.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV      # cluster, CPU
  python remedies.py rules SCORE --sim188 SIM --sim184 SIM --score188 SCORE --s187 SCORE [--finals TXT] [--summary TXT]

Run with PYTHONPATH=<stage205>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import batches as B
import memorisation as M
import seed_stability as S

SEEDS = (42, 1, 2)
RUNS = {"C": "adni_n4_96_codebatch_predict1_c20_20k_j3_s{}",  # stage 131
        "N": "adni_n4_96_codebatch_predict1_c20_20k_j3_bscale05_s{}",  # stage 205: --backbone-scale 0.5
        "W": "adni_n4_96_codebatch_predict1_c20_20k_j3_wd01_s{}",  # stage 205: --weight-decay 0.1
        "D": "adni_n4_96_codebatch_predict1_c20_20k_j3_hdrop02_s{}",  # stage 205: --head-dropout 0.2
        "R": "adni_n4_96_codebatch_predict1_c20_20k_j3_recon_s{}"}  # stage 206: --recon-weight auto
ARMS = ("C", "N", "W", "D", "R")
NEW = ("N", "W", "D", "R")  # read by the rules
COMPARED = NEW  # each against C
NAMES = {"N": "stage 205 N, a smaller backbone (channels halved)", "W": "stage 205 W, weight decay 0.1",
         "D": "stage 205 D, dropout 0.2 in the head", "R": "stage 206 R, a reconstruction term"}
EXPORTS = {"N": "stage205", "W": "stage205", "D": "stage205", "R": "stage206"}
STAGE196 = {"D": 0.0710, "delta_A": -0.0303, "delta_F": -0.047}  # stage 196's T, for the described replication
GATE_G = 0.005  # C's recomputed own-part drops against stage 188's
GATE_A = 0.002  # C's M against stage 187's c20 (stage 187's replica tolerance)
MIN_SEEDS = 2  # gate T
M_B = 0.08  # rule B: stage 188's simulation, two equally memorising arms of three seeds (95th pct .053/.076)
SHIFT, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # rule A: stage 187's rules J and L
SEED = 181  # stage 181's resamples, as stage 187


def paths(root):
    """label -> export: C (stage 131), T (stage 196), Y (this stage), and stage 175's 64-unit autoencoders (described)."""
    root = Path(root)
    out = {f"C_s{s}": root / "stage131" / "exports" / f"{RUNS['C'].format(s)}.npz" for s in SEEDS}
    for x in COMPARED:
        out.update({f"{x}_s{s}": root / EXPORTS[x] / "exports" / f"{RUNS[x].format(s)}.npz" for s in SEEDS})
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
    """Stage 184's a over all subjects for every planned pair; rule S's cells (each new arm against C)."""
    whole = {k: np.concatenate(v, axis=1) for k, v in codes.items()}
    n = next(iter(whole.values())).shape[1]
    pairs, boots, _ = S.plan_pairs(whole, plan_of(list(whole)), S.fold_list(n), S.counts_of(n), S.READOUTS, log=True)
    cells = {x: S.comparison(pairs, boots, x, "C") for x in COMPARED
             if len(arm(codes, x)) >= MIN_SEEDS and len(arm(codes, "C")) >= 2}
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
    readable measures), over all subjects and the held-out subjects; each new arm's paired difference from C."""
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
    for x in COMPARED:
        if x in per and "C" in per:
            blk = {}
            for i, key in enumerate(("all", "heldout")):
                d, ds = per[x][i][0] - per["C"][i][0], per[x][i][1] - per["C"][i][1]
                blk[key] = summary(d[readable].mean(), ds[:, readable].mean(1))
            out["delta"][x] = blk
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
        key = "whole" if k == 0 else "own"
        out[key] = arm_stats(r2, boot, r2h, booth, readable)
        print(f"anatomy {key}: {out[key]['readable']} readable; M "
              f"{json.dumps({x: round(m['all']['point'], 4) for x, m in out[key]['M'].items()})}", flush=True)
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
    for x, cell in cells.items():
        print(f"rule S cell {x}: D ({x} - C) {cell['D']}", flush=True)
    result["anatomy"] = anatomy({k: str(found[k]) for k in codes if S.side_of(k) != "AE"}, a)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def verdict_b(drops_c, drops_x, margin=M_B):
    delta = float(np.median(drops_c) - np.median(drops_x))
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


def reading(s, a, f, b, arm):
    """Each stage's reading (NOTES.md): stage 206's for R (rules S, A, F; B reported), stage 205's for N, W, D (rules B,
    S, A, F)."""
    keeps = a in ("level", "gains anatomy") and f in ("level", "gains anatomy")
    costs = "costs anatomy" in (a, f)
    if arm == "R":
        if s == "agree more" and keeps:
            return "a remedy"
        if s == "agree more" and costs:
            return "agreement at a cost to anatomy"
        if s in ("no difference beyond seed noise", "agree less") and keeps:
            return "no gain in agreement"
        if s != "agree more" and costs:
            return "costs anatomy, no gain"
        return f"described as it comes (S {s}; A {a}; F {f}; B {b})"
    if costs:
        return "costs anatomy"
    if b == "less memorisation" and s == "agree more" and keeps:
        return "a remedy"
    if b == "less memorisation" and keeps:
        return "less memorisation only"
    if b == "no difference" and s == "no difference beyond seed noise" and a == "level" and f == "level":
        return "no effect"
    return f"described as it comes (B {b}; S {s}; A {a}; F {f})"


def gates(sc, ref188, s187):
    c = sc["memorisation"].get("C", {})
    gaps = {s: abs(c[s]["own"]["drop"] - ref188[s]["own"]["drop"]) for s in ref188 if s in c}
    g = len(gaps) == len(SEEDS) and max(gaps.values()) <= GATE_G
    an = sc.get("anatomy", {})
    agaps = {key: abs(an[key]["M"]["C"]["all"]["point"] - s187[key]["M"]["c20"]["point"])
             for key in ("whole", "own") if key in an and "C" in an[key]["M"]}
    a = len(agaps) == 2 and max(agaps.values()) <= GATE_A
    t = {x: len(sc["memorisation"].get(x, {})) >= MIN_SEEDS and x in sc["agreement"]["cells"]
         and an.get("whole", {}).get("M", {}).get(x, {}).get("seeds", 0) >= MIN_SEEDS for x in NEW}
    return {"G": g, "A": a, "T": t}, {"G": gaps, "A": agaps}


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def rules(score_path, sim188_path, sim184_path, score188_path, s187_path, finals_path=None, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    d_star = M.d_star(json.loads(Path(sim188_path).read_text()))
    margin = S.null_margin(json.loads(Path(sim184_path).read_text()))["adni"]["margin"]
    ref188 = json.loads(Path(score188_path).read_text())["groups"]["contrastive_2mm"]["seeds"]
    s187 = json.loads(Path(s187_path).read_text())
    g, detail = gates(sc, ref188, s187)
    mem, an = sc["memorisation"], sc.get("anatomy", {})
    lines = ["Stages 205 and 206: memorisation remedies at 2 mm (rules in causal/stage205/ and stage206/NOTES.md)",
             f"subjects: {sc['subjects']}; missing exports: {sc['missing'] or 'none'}",
             f"d* (stage 188) {d_star:.3f}; margin for D (stage 184) {margin:.3f}; m_B {M_B:.2f}; rule A {SHIFT}/{LEVEL}/"
             f"{LEVEL_INTERVAL}", "",
             f"gate G (C's drops against stage 188's, within {GATE_G}): {'passes' if g['G'] else 'FAILS'} "
             f"({', '.join(f's{k} {v:.4f}' for k, v in detail['G'].items())})",
             f"gate A (C's M against stage 187's c20, within {GATE_A}): {'passes' if g['A'] else 'FAILS'} "
             f"({', '.join(f'{k} {v:.4f}' for k, v in detail['A'].items())})",
             "gate T (at least two seeds): " + ", ".join(f"{x} {'passes' if ok else 'FAILS'}" for x, ok in g["T"].items())]
    v = {"gate_G": g["G"], "gate_A": g["A"], "gate_T": g["T"]}
    for side in ARMS:
        for seed, row in mem.get(side, {}).items():
            lines.append("   " + M.seed_line(f"{side} seed {seed}", row))
    drops_c = [r["own"]["drop"] for r in mem.get("C", {}).values()]
    for x in NEW:
        lines.append("")
        if not (g["G"] and g["A"] and g["T"][x]):
            v[x] = {"reading": "not read (a gate fails)"}
            lines.append(f"ARM {x} ({NAMES[x]}): NOT READ (a gate fails)")
            continue
        b, delta = verdict_b(drops_c, [r["own"]["drop"] for r in mem[x].values()])
        cell = sc["agreement"]["cells"][x]
        s = verdict_s(cell["D"], margin)
        da, df = an["whole"]["delta"][x]["all"], an["own"]["delta"][x]["all"]
        a, f = verdict_a(da), verdict_a(df)
        r = reading(s, a, f, b, x)
        v[x] = {"B": b, "delta_B": delta, "S": s, "D": cell["D"], "A": a, "delta_A": da, "F": f, "delta_F": df,
                "reading": r}
        lines += [f"ARM {x} ({NAMES[x]}): {r.upper()}",
                  f"   RULE S: {s} (D = {x}'s median a − C's = {fmt(cell['D'])}); a K′: {x} {B.fmt_arm(cell['C'])}; "
                  f"C {B.fmt_arm(cell['A'])}",
                  f"   RULE A: {a} (Δ_A = {x}'s M − C's, whole table, all subjects = {fmt(da)}); M {x} "
                  f"{an['whole']['M'][x]['all']['point']:.3f}, C {an['whole']['M']['C']['all']['point']:.3f}",
                  f"   RULE F: {f} (Δ_F = {x}'s M − C's, the measures' own parts, all subjects = {fmt(df)}); M {x} "
                  f"{an['own']['M'][x]['all']['point']:.3f}, C {an['own']['M']['C']['all']['point']:.3f}",
                  f"   RULE B: {b} (Δ_B = C's median own-part drop − {x}'s = {delta:+.3f}); rule M on {x} alone "
                  f"(described): {M.verdict_m(mem[x], d_star)}"]
    if "T" in sc["agreement"]["cells"] and "T" in an.get("whole", {}).get("delta", {}):
        dt, at, ft = sc["agreement"]["cells"]["T"]["D"], an["whole"]["delta"]["T"]["all"], an["own"]["delta"]["T"]["all"]
        lines += ["", f"T ({NAMES['T']}), described, recomputed against stage 196's (D +{STAGE196['D']:.3f}, Δ_A "
                  f"{STAGE196['delta_A']:+.3f}, Δ_F {STAGE196['delta_F']:+.3f}): D {fmt(dt)}; Δ_A {fmt(at)}; Δ_F {fmt(ft)}"]
        v["T_described"] = {"D": dt, "delta_A": at, "delta_F": ft}
    lines += ["", "described:"]
    for key in ("whole", "own"):
        if key in an:
            lines.append(f"   M, {key} ({an[key]['readable']} measures): " + "; ".join(
                f"{x} all {m['all']['point']:.3f}, held-out {m['heldout']['point']:.3f}" for x, m in an[key]["M"].items())
                + " | Δ against C: " + "; ".join(f"{x} all {fmt(d['all'])}, held-out {fmt(d['heldout'])}"
                                                 for x, d in an[key]["delta"].items()))
    for side in ARMS:
        rows = mem.get(side, {})
        if rows:
            lines.append(f"   {side}: own part training → new " + ", ".join(
                f"{r['own']['train']:.2f} → {r['own']['new']:.2f}" for r in rows.values()) + "; whole code "
                + ", ".join(f"{r['whole']['train']:.2f} → {r['whole']['new']:.2f}" for r in rows.values()))
    for x in ARMS:
        cells = [v[view]["kernel"] for k, v in sc.get("pairs", {}).items()
                 if S.side_of(k.split(" -> ")[0]) == x and S.side_of(k.split(" -> ")[1]) == x for view in ("T1", "FLAIR")]
        if cells:
            spec = np.median(np.array([c["spectrum"] for c in cells]), 0)
            lines.append(f"   {x}: seed agreement weighted by variance (P, kernel) {np.median([c['P'] for c in cells]):.3f}; "
                         "per direction (median, strongest first) " + " ".join(f"{s:.2f}" for s in spec))
    dsc = sc["agreement"]["described"]
    lines.append("   64-unit autoencoders predicting each arm (a, kernel | ridge): " + "; ".join(
        f"{x} {B.fmt(dsc[f'AE_to_{x}'])} | {B.fmt(dsc[f'AE_to_{x}_linear'])}" for x in ARMS))
    if finals_path and Path(finals_path).exists():
        lines.append("   step 20,000 (top-1 new / training subjects, held-out loss, training loss; R's training loss "
                     "includes its reconstruction term):")
        for run, rec in B.finals_of(Path(finals_path).read_text()).items():
            lines.append(f"      {run}: {rec.get('new', float('nan')):.3f} / {rec.get('train', float('nan')):.3f}, "
                         f"{rec.get('heldout', float('nan')):.3f}, {rec.get('loss', float('nan')):.3f}")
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
