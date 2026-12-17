"""Stage 228 (rules in causal/stage228/NOTES.md, written 16 Dec before this code or any run): does C's pipeline carry
the 2 mm 20-unit seed-agreement gap? Arm P (the autoencoder's encoder trained by reconstruction alone on C's pipeline,
the fourth cell of stage 222's network x objective table) against stage 220's CV and the 20-unit autoencoders (ae20,
stage 157) (rule P); P without the shifts and rotations (PJ, rule J) and without the residual channel (PQ, rule Q),
each against P. Stage 222's remedies222.py (9f1456921f24) with the arms, gates and rules changed; its measures and
settings are unchanged (stage 184's a through stage 205's copy of seed_stability.py, stage 188's memorisation, stage
187's anatomy readout).

  python remedies228.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV    # cluster, CPU
  python remedies228.py rules SCORE --sim184 SIM --finals TXT [--summary TXT]                            # PC

Run with PYTHONPATH=<stage228>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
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
STEM = "stage228/{}/adni_n4_96_codebatch_predict0_c20_20k_{}_s{{}}{}.npz"
TAGS = {"P": "j3_aerecon", "PJ": "j0_aerecon", "PQ": "j3_nores_aerecon"}
RUNS = {
    "C": "stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{}.npz",  # stage 131 (A100): gate R
    "CV": "stage220/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s{}.npz",  # stage 220: C on V100s
    "A": "stage222/exports/adni_n4_96_codebatch_predict0_c20_20k_j3_recononly_s{}.npz",  # described
    "E": "stage222/exports/adni_n4_96_codebatch_predict0_c20_20k_j3_aeenc_s{}.npz",  # described
    "AE": "stage157/ae96_u20_s{}/trained.npz",  # the 20-unit 2 mm autoencoders
    **{x: STEM.format("exports", t, "") for x, t in TAGS.items()},
    **{f"{x}10": STEM.format("exports_10k", t, "_step10k") for x, t in TAGS.items()},  # described
    **{f"{x}b": STEM.format("exports_best", t, "_best") for x, t in TAGS.items()},  # described
}
SIDES = tuple(RUNS)
REF = "CV"
NEW = ("P", "PJ", "PQ")
MEMORISED = ("C", "CV", "A", "E", "AE", *NEW)
ANATOMY = ("CV", "A", "E", "AE", *NEW)
ANATOMY_REFS = ("CV", "AE")
NAMES = {"P": "the autoencoder's encoder and loss on C's pipeline", "PJ": "P without the shifts and rotations",
         "PQ": "P without the residual channel"}
GATE_R = {"C": 0.723885, "AE": 0.887425}  # stage 184's medians (stages 205, 219 and 222 reproduce them)
GATE_R_TOL = 0.002
MIN_SEEDS = 2  # gate T
GATE_L_RECON = 0.5  # training reconstruction loss (50-step average) at step 20,000 at most half its first (stage 222's L2)
LAST, MIDDLE = 20000, 10000
WANTED = [("P", "CV"), ("P", "AE"), ("PJ", "P"), ("PQ", "P"), ("P", "C"), ("AE", "CV"), ("CV", "C"), ("P", "A"),
          ("P", "E"), ("A", "CV"), ("E", "CV"), ("PJ", "CV"), ("PQ", "CV"), ("PJ", "AE"), ("PQ", "AE"),
          *((f"{x}10", x) for x in NEW), *((f"{x}b", x) for x in NEW)]
CROSS = (("P", "AE"), ("AE", "P"), ("P", "A"), ("A", "P"))


def paths(root):
    root = Path(root)
    return {f"{side}_s{s}": root / RUNS[side].format(s) for side in SIDES for s in SEEDS}


def arm(labels, side):
    return [k for k in labels if S.side_of(k) == side]


def plan_of(labels):
    """Every ordered pair within each side; P with ae20 and with A, both ways (described)."""
    side = {s: arm(labels, s) for s in SIDES}
    plan = {i: [j for j in side[s] if j != i] for s in SIDES for i in side[s]}
    for x, y in CROSS:
        for i in side[x]:
            plan[i] = plan.get(i, []) + side[y]
    return {i: t for i, t in plan.items() if t}


def cells_of(pairs, boots, labels):
    """D for each compared pair of sides with at least two seeds each: (first, second) -> stage 184's comparison."""
    return {f"{x}-{y}": S.comparison(pairs, boots, x, y) for x, y in WANTED
            if len(arm(labels, x)) >= MIN_SEEDS and len(arm(labels, y)) >= MIN_SEEDS}


def agreement(codes):
    whole = {k: np.concatenate(v, axis=1) for k, v in codes.items()}
    n = next(iter(whole.values())).shape[1]
    pairs, boots, _ = S.plan_pairs(whole, plan_of(list(whole)), S.fold_list(n), S.counts_of(n), S.READOUTS, log=True)
    cells = cells_of(pairs, boots, list(whole))
    side = S.side_of
    described = {}
    for x, y in CROSS:
        described[f"{x}_to_{y}"] = B.summary_of(pairs, lambda i, x=x: side(i) == x, lambda j, y=y: side(j) == y)
    return cells, described, S.flatten(pairs)


def memorised(codes, n_train):
    """Stage 188's measure for each side with at least two seeds, each seed's own part against its own side's seeds."""
    labels = M.fold_labels(n_train)
    out = {}
    for side in MEMORISED:
        group = {int(k.split("_s")[1]): codes[k] for k in arm(codes, side)}
        if len(group) >= MIN_SEEDS:
            t = time.time()
            out[side] = M.measure(group, labels)
            for seed, r in out[side].items():
                print(M.seed_line(f"{side} seed {seed}", r), flush=True)
            print(f"memorisation {side}: {time.time() - t:.0f} s", flush=True)
    return out


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def arm_stats(r2, boot, r2h, booth, readable):
    """M per side (width.per_measure), all subjects and held-out subjects; each side's paired difference from CV and
    from ae20."""
    import width as W

    out = {"readable": int(readable.sum()), "M": {}, "delta": {}}
    per = {}
    for x in ANATOMY:
        labs = [f"{x}_s{s}" for s in SEEDS if f"{x}_s{s}" in r2]
        if not labs:
            continue
        per[x] = (W.per_measure(r2, boot, labs), W.per_measure(r2h, booth, labs))
        (p, s), (q, t) = per[x]
        out["M"][x] = {"seeds": len(labs), "all": summary(p[readable].mean(), s[:, readable].mean(1)),
                       "heldout": summary(q[readable].mean(), t[:, readable].mean(1))}
    for x in ANATOMY:
        for ref in ANATOMY_REFS:
            if x != ref and x in per and ref in per:
                blk = {}
                for i, key in enumerate(("all", "heldout")):
                    d, ds = per[x][i][0] - per[ref][i][0], per[x][i][1] - per[ref][i][1]
                    blk[key] = summary(d[readable].mean(), ds[:, readable].mean(1))
                out["delta"][f"{x}-{ref}"] = blk
    return out


def anatomy(codes, a):
    """Stage 187's readout (cross-fitted K' over the subjects with FreeSurfer anchors), as stage 205's remedies.py."""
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
        print(f"anatomy {key}: {out[key]['readable']} readable; M "
              f"{json.dumps({x: round(m['all']['point'], 4) for x, m in out[key]['M'].items()})}", flush=True)
    return out


def score(out, a):
    found = paths(a.adni)
    codes, missing, (n_train, n_new) = B.load(found)
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects", flush=True)
    result = {"subjects": {"train": n_train, "new": n_new}, "missing": missing, "loaded": sorted(codes)}
    result["memorisation"] = memorised({k: v for k, v in codes.items() if S.side_of(k) in MEMORISED}, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    cells, described, pairs = agreement(codes)
    result["agreement"] = {"cells": cells, "described": described}
    result["pairs"] = pairs
    Path(out).write_text(json.dumps(result, indent=1))
    for x, cell in cells.items():
        print(f"cell {x}: D {cell['D']}", flush=True)
    result["anatomy"] = anatomy({k: str(found[k]) for k in codes if S.side_of(k) in ANATOMY}, a)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) ----------------------------------------------------------------------------------------------------

TOP1 = re.compile(r"^step +(\d+) val top-1 ([0-9.]+) \(train ([0-9.]+)\).*held-out loss ([0-9.]+)")
RECON = re.compile(r"^step +(\d+) held-out reconstruction loss ([0-9.]+)")
TRAIN_LOSS = re.compile(r"^step +(\d+) ((?:[a-z_]+ [0-9.]+ )+)[0-9.]+s/step")
AE_VAL = re.compile(r"validation t1 ([0-9.]+) flair ([0-9.]+)")
BEST = re.compile(r"best held-out reconstruction at step (\d+)")


def finals_of(text):
    """The job's finals.txt ("RUN: line") -> {run: {step: {...}}}, ae20's best validation losses and each new run's
    best-held-out step."""
    out = {}
    for line in text.splitlines():
        if ": " not in line:
            continue
        run, rest = line.split(": ", 1)
        rec = out.setdefault(run, {})
        if m := TOP1.match(rest):
            rec.setdefault(int(m[1]), {}).update(top1_new=float(m[2]), top1_train=float(m[3]), heldout=float(m[4]))
        elif m := RECON.match(rest):
            rec.setdefault(int(m[1]), {})["recon"] = float(m[2])
        elif m := TRAIN_LOSS.match(rest):
            words = m[2].split()
            rec.setdefault(int(m[1]), {})["train"] = {words[i]: float(words[i + 1]) for i in range(0, len(words), 2)}
        elif m := AE_VAL.search(rest):
            rec["ae_validation"] = {"t1": float(m[1]), "flair": float(m[2])}
        elif m := BEST.search(rest):
            rec["best_step"] = int(m[1])
    return out


def run_side(run):
    for side in NEW:
        stem = Path(RUNS[side]).name.replace("_s{}.npz", "_s")
        if run.startswith(stem) and run[len(stem):].isdigit():
            return side
    return None


def gate_l(finals):
    """Per seed of P, PJ and PQ: whether it trained (NOTES.md gate L: stage 222's L2), with the numbers."""
    out = {x: {} for x in NEW}
    for run, rec in finals.items():
        side = run_side(run)
        if side is None:
            continue
        logged = sorted(k for k, v in rec.items() if isinstance(k, int) and "recon" in v.get("train", {}))
        first = rec[logged[0]]["train"]["recon"] if logged else None
        last = rec.get(LAST, {}).get("train", {}).get("recon")
        ok = first is not None and last is not None and logged[0] < LAST and last <= GATE_L_RECON * first
        held = sorted(k for k, v in rec.items() if isinstance(k, int) and "recon" in v)
        out[side][run] = {"first": first, "last": last, "heldout_first": rec[held[0]]["recon"] if held else None,
                          "heldout_last": rec.get(LAST, {}).get("recon"), "passes": bool(ok)}
    return out


def gate_l_text(run, r):
    seed = run.rsplit("_", 1)[1]
    if r["first"] is None or r["last"] is None:
        return f"{seed} missing"
    held = ("" if r["heldout_first"] is None or r["heldout_last"] is None
            else f"; held-out {r['heldout_first']:.5f} → {r['heldout_last']:.5f}, described")
    return f"{seed} training reconstruction {r['first']:.3f} → {r['last']:.3f}{held}"


def verdict_p(d, delta, margin):
    """Rule P: D_P against CV, Δ_P against ae20 (NOTES.md)."""
    if delta["point"] <= -margin and delta["hi"] < 0:
        if abs(d["point"]) < margin:
            return "the pipeline, all of it"
        if d["point"] >= margin and d["lo"] > 0:
            return "the pipeline, part of it"
        return "described"
    if abs(delta["point"]) < margin:
        return "not the pipeline"
    return "described"


def verdict_piece(d, margin):
    """Rules J and Q: the arm without the piece against P (NOTES.md)."""
    if d["point"] >= margin and d["lo"] > 0:
        return "the piece lowers agreement"
    if abs(d["point"]) < margin:
        return "not the piece"
    if d["point"] <= -margin and d["hi"] < 0:
        return "the piece raises agreement"
    return "described"


def reading(p, j, q):
    """The rules read together (NOTES.md, fixed before results). J and Q count only when P reads the pipeline."""
    if p == "not the pipeline":
        return ("not the pipeline: the autoencoder's encoder and loss agree like ae20 even on C's pipeline, so the gap is "
                "how network and objective combine")
    if p not in ("the pipeline, all of it", "the pipeline, part of it"):
        return f"described as it comes (P {p})"
    lowers = "the piece lowers agreement"
    if j == lowers and q == lowers:
        return f"{p}: both the shifts and rotations and the residual channel carry it (shares described, not added)"
    if j == lowers:
        return f"{p}: the shifts and rotations carry it, in the share D_J covers (a trade with anatomy, stage 187)"
    if q == lowers:
        return f"{p}: the residual channel carries it, in the share D_Q covers"
    if j == "not the piece" and q == "not the piece":
        return (f"{p}: neither the moves nor the residual channel; the gap sits in what P keeps from C beside them "
                "(code batches, last-step export, C's optimizer, learning rate and clip)")
    return f"described as it comes (P {p}; J {j}; Q {q})"


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def median_a(cell, which):
    return cell[which]["kernel"]["a"]["median"]


def side_median(cells, side):
    """The side's median a from any cell that holds it (seed_stability.comparison: 'C' the first side, 'A' the
    second)."""
    for key, cell in cells.items():
        x, y = key.split("-")
        if x == side:
            return median_a(cell, "C")
        if y == side:
            return median_a(cell, "A")
    return None


def rules(score_path, sim184_path, finals_path, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    margin = S.null_margin(json.loads(Path(sim184_path).read_text()))["adni"]["margin"]
    finals = finals_of(Path(finals_path).read_text()) if finals_path and Path(finals_path).exists() else {}
    cells, mem, an = sc["agreement"]["cells"], sc["memorisation"], sc.get("anatomy", {})
    loaded = sc["loaded"]
    seeds = {side: len(arm(loaded, side)) for side in SIDES}
    lines = ["Stage 228: does C's pipeline carry the 2 mm seed-agreement gap? (rules in causal/stage228/NOTES.md)",
             f"subjects: {sc['subjects']}; missing exports: {sc['missing'] or 'none'}",
             f"seeds loaded: {seeds}; margin m (stage 184's null) {margin:.3f}", ""]
    v = {"margin": margin}
    got = {side: side_median(cells, side) for side in GATE_R}
    gate_r = all(got[s] is not None and abs(got[s] - GATE_R[s]) <= GATE_R_TOL for s in GATE_R)
    gate_t = {x: seeds[x] >= MIN_SEEDS for x in (*NEW, "AE", REF)}
    gl = gate_l(finals)
    gate_lx = {x: bool(gl[x]) and all(r["passes"] for r in gl[x].values()) for x in NEW}
    gates_pass = gate_r and all(gate_t.values()) and all(gate_lx.values())
    v["gates"] = {"R": gate_r, "R_values": got, "T": gate_t, "L": gate_lx, "L_detail": gl}
    lines += [
        f"gate R (C {GATE_R['C']}, ae20 {GATE_R['AE']}, within {GATE_R_TOL}): {'passes' if gate_r else 'FAILS'} ("
        + ", ".join(f"{s} {'missing' if x is None else f'{x:.6f}'}" for s, x in got.items()) + ")",
        "gate T (at least two seeds): " + ", ".join(f"{x} {'passes' if ok else 'FAILS'}" for x, ok in gate_t.items()),
        "gate L (each arm trained): " + "; ".join(
            f"{x} {'passes' if gate_lx[x] else 'FAILS'} (" + ", ".join(gate_l_text(run, r) for run, r in gl[x].items())
            + ")" for x in NEW),
        ""]
    if "AE-CV" in cells:
        lines.append(f"G = a(ae20) − a(CV) = {fmt(cells['AE-CV']['D'])} (described)")
    if not gates_pass:
        lines.append("NOT READ: a gate fails")
        v["reading"] = "not read (a gate fails)"
    else:
        d, delta = cells["P-CV"]["D"], cells["P-AE"]["D"]
        p = verdict_p(d, delta, margin)
        v["P"] = {"verdict": p, "D": d, "delta": delta}
        lines += [f"RULE P (P: {NAMES['P']}): {p.upper()}",
                  f"   D_P = a(P) − a(CV) = {fmt(d)}; Δ_P = a(P) − a(ae20) = {fmt(delta)}",
                  f"   a K′: P {B.fmt_arm(cells['P-CV']['C'])}; CV {B.fmt_arm(cells['P-CV']['A'])}; "
                  f"ae20 {B.fmt_arm(cells['P-AE']['A'])}"]
        read_pieces = p in ("the pipeline, all of it", "the pipeline, part of it")
        piece = {}
        for x, name in (("PJ", "J"), ("PQ", "Q")):
            dx = cells[f"{x}-P"]["D"]
            piece[name] = verdict_piece(dx, margin)
            v[name] = {"verdict": piece[name], "D": dx, "read": read_pieces}
            lines += [f"RULE {name} ({x}: {NAMES[x]}): {piece[name].upper()}"
                      + ("" if read_pieces else " (described: rule P does not read the pipeline)"),
                      f"   D_{name} = a({x}) − a(P) = {fmt(dx)}; a K′: {x} {B.fmt_arm(cells[f'{x}-P']['C'])}"]
        v["reading"] = reading(p, piece["J"], piece["Q"]) if read_pieces else reading(p, None, None)
        lines += ["", f"READING: {v['reading'].upper()}"]
    lines += ["", "described:"]
    for key in ("P-C", "CV-C", "P-A", "P-E", "A-CV", "E-CV", "PJ-CV", "PQ-CV", "PJ-AE", "PQ-AE"):
        if key in cells:
            x, y = key.split("-")
            lines.append(f"   {x} against {y.replace('AE', 'ae20')}: D {fmt(cells[key]['D'])}; a {x} "
                         f"{B.fmt_arm(cells[key]['C'])}")
    for x in NEW:
        best = sorted(rec.get("best_step") for run, rec in finals.items() if run_side(run) == x and "best_step" in rec)
        for suffix, what in (("10", "step 10,000"), ("b", f"the best held-out checkpoint (steps {best})")):
            key = f"{x}{suffix}-{x}"
            if key in cells:
                c = cells[key]
                lines.append(f"   {x} at {what}: a {B.fmt_arm(c['C'])}; minus step 20,000 D {fmt(c['D'])}")
    dsc = sc["agreement"]["described"]
    lines.append("   cross-arm a (kernel, median over pairs): " + "; ".join(
        f"{k.replace('_to_', ' → ').replace('AE', 'ae20')} {B.fmt(s)}" for k, s in dsc.items()))
    for side in MEMORISED:
        rows = mem.get(side, {})
        if rows:
            lines.append(f"   {side}: own part training → new " + ", ".join(
                f"{r['own']['train']:.2f} → {r['own']['new']:.2f}" for r in rows.values()) + "; whole code (T1–FLAIR) "
                + ", ".join(f"{r['whole']['train']:.2f} → {r['whole']['new']:.2f}" for r in rows.values()))
    for side in SIDES:
        cs = [rec[view]["kernel"] for k, rec in sc.get("pairs", {}).items()
              if S.side_of(k.split(" -> ")[0]) == side and S.side_of(k.split(" -> ")[1]) == side for view in ("T1", "FLAIR")]
        if cs:
            spec = np.median(np.array([c["spectrum"] for c in cs]), 0)
            lines.append(f"   {side}: P (kernel) {np.median([c['P'] for c in cs]):.3f}; per direction (median, strongest "
                         "first) " + " ".join(f"{s:.2f}" for s in spec))
    for key in ("whole", "own"):
        if key in an:
            lines.append(f"   anatomy M, {key} ({an[key]['readable']} measures): " + "; ".join(
                f"{x} all {m['all']['point']:.3f}, held-out {m['heldout']['point']:.3f}" for x, m in an[key]["M"].items())
                + " | Δ: " + "; ".join(f"{k} all {fmt(d['all'])}" for k, d in an[key]["delta"].items()))
    if finals:
        lines.append("   logs (step: top-1 new / training, held-out InfoNCE; held-out reconstruction; training terms):")
        for run, rec in finals.items():
            if "ae_validation" in rec:
                lines.append(f"      {run}: best validation loss T1 {rec['ae_validation']['t1']:.5f} FLAIR "
                             f"{rec['ae_validation']['flair']:.5f}")
                continue
            for step in sorted(k for k in rec if isinstance(k, int)):
                r = rec[step]
                parts = []
                if "top1_new" in r:
                    parts.append(f"top-1 {r['top1_new']:.3f} / {r['top1_train']:.3f}, held-out {r['heldout']:.3f}")
                if "recon" in r:
                    parts.append(f"held-out reconstruction {r['recon']:.5f}")
                if "train" in r:
                    parts.append(" ".join(f"{k} {x:.3f}" for k, x in r["train"].items()))
                lines.append(f"      {run} step {step}: " + "; ".join(parts))
            if "best_step" in rec:
                lines.append(f"      {run}: best held-out reconstruction at step {rec['best_step']}")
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
    r.add_argument("--sim184", required=True)
    r.add_argument("--finals")
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.sim184, a.finals, a.summary)


if __name__ == "__main__":
    main()
