"""Stage 260, part X (rules in causal/stage260/NOTES.md, written 18 Dec 12:39 before this code or any of its results):
the two seed comparisons on one test. Every code is cut to its top 20 principal components (seed_stability.reduce:
each view standardized and fitted on the training subjects); each seed's cut code then predicts each other seed's cut
code (20 -> 20) with stage 184's a: K', five folds over every subject, views averaged, the median over the six ordered
pairs, intervals from stage 184's shared resamples of subjects. Gate R_X recomputes the two old tests in the same job:
stage 222's 20-unit test (E20, C20: the whole code predicts the other seed's whole code) and part S's 512-unit test
(E512, c512: the whole code predicts the other seed's top 20).

  python matched260.py score OUT --adni DIR                       # cluster, CPU: aggregates only
  python matched260.py rules SCORE [--summary TXT] [--json JSON]  # PC

Run with PYTHONPATH=<stage260>:<stage222>:. The measure is stage 222's copy of seed_stability.py (daf32adad324),
unchanged; the exports load through part S's seeds260.load. Everything written is an aggregate over subjects.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import seed_stability as S
import seeds260 as P

SEEDS = (42, 1, 2)
CUT = 20
ARMS = {  # side -> export, relative to the cluster checkout's adni/ folder
    "E20": "stage222/exports/adni_n4_96_codebatch_predict0_c20_20k_j3_aeenc_s{}.npz",  # stage 222's E (V100)
    "E512": P.WIDE["E512"],  # stage 251 (V100)
    "C20": "stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{}.npz",  # stage 131's C (A100)
    "c512": P.WIDE["c512"],  # stage 150 (A100)
    "ae20": "stage157/ae96_u20_s{}/trained.npz",  # described
    "ae512": P.WIDE["ae512"],  # described
    "CV": "stage220/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s{}.npz",  # described: C on V100s
}
RULE_ARMS = ("E20", "E512", "C20", "c512")
WIDTH_RULES = {"W_E": ("E512", "E20"), "W_C": ("c512", "C20")}
DESCRIBED = {"W_AE": ("ae512", "ae20"), "E512-c512": ("E512", "c512"), "E20-C20": ("E20", "C20"),
             "CV-C20": ("CV", "C20")}
OLD_NARROW = ("E20", "C20")  # stage 222's test: whole -> whole
OLD_WIDE = ("E512", "c512")  # part S's test: whole -> the other seed's top 20
GATE_RX = {"E20": 0.743810, "C20": 0.723885, "E512": 0.917144, "c512": 0.605422}
TOL = 0.002
MARGIN = 0.03  # stage 184's null at n = 1,552 with three seeds per arm
SEEDS_NEEDED = 3  # gate T, for the rule arms
MIN_SEEDS = 2  # a described arm
W_WORDS = ("wider agrees more", "no different", "wider agrees less")
I_WORDS = ("grows with width", "no different", "shrinks with width")


# --- the measure (cluster) -----------------------------------------------------------------------------------------


def paths(root):
    r = Path(root)
    return {f"{side}_s{s}": r / pattern.format(s) for side, pattern in ARMS.items() for s in SEEDS}


def cut_side(side):
    return f"{side}pc{CUT}"


def cut_label(side, seed):
    return f"{cut_side(side)}_s{seed}"


def codes_of(codes, n_train):
    """Every arm's cut code (2, n, CUT) over all subjects, fitted on the training subjects; the whole codes kept only
    for the old tests' arms."""
    whole = {k: np.concatenate(v, axis=1) for k, v in codes.items()}
    fit = np.arange(n_train)
    cut = {cut_label(S.side_of(k), P.seed_of(k)): S.reduce(w, fit, CUT) for k, w in whole.items()}
    keep = {k: w for k, w in whole.items() if S.side_of(k) in OLD_NARROW + OLD_WIDE}
    return {**keep, **cut}


def plan_of(labels):
    """Within each arm: each seed's cut code predicts each other seed's cut code; for the old tests' arms also the
    whole code predicts each other seed's whole code (stage 222's) or top 20 (part S's)."""
    plan = {}
    for side in ARMS:
        mine = [P.seed_of(k) for k in labels if S.side_of(k) == side]
        for i in mine:
            others = [j for j in mine if j != i]
            if not others:
                continue
            plan[cut_label(side, i)] = [cut_label(side, j) for j in others]
            if side in OLD_NARROW:
                plan[f"{side}_s{i}"] = [f"{side}_s{j}" for j in others]
            elif side in OLD_WIDE:
                plan[f"{side}_s{i}"] = [cut_label(side, j) for j in others]
    return plan


def medians(pairs, boots, side):
    """The median over a side's within-side pairs of a (kernel, views averaged), and the same median per resample."""
    sel = [k for k in pairs if S.side_of(k[0]) == side and S.side_of(k[1]) == side]
    point = float(np.median([S.view_mean(pairs[k], "kernel") for k in sel]))
    return point, np.median(np.stack([boots[k] for k in sel]), 0)


def interaction(pairs, boots):
    """I = [a20(E512) - a20(c512)] - [a20(E20) - a20(C20)], paired over the shared resamples."""
    (pe, se), (pc, sc), (qe, te), (qc, tc) = (medians(pairs, boots, cut_side(x)) for x in ("E512", "c512", "E20", "C20"))
    return S.summary((pe - pc) - (qe - qc), (se - sc) - (te - tc))


def score(out, root):
    codes, missing, (n_train, n_new) = P.load(paths(root))
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects", flush=True)
    labels = sorted(codes)
    seeds = {side: len(P.arm(labels, side)) for side in ARMS}
    n = n_train + n_new
    pairs, boots, _ = S.plan_pairs(codes_of(codes, n_train), plan_of(labels), S.fold_list(n), S.counts_of(n),
                                   S.READOUTS, log=True)
    ok = [side for side in ARMS if seeds[side] >= MIN_SEEDS]
    a20 = {side: S.arm_summary({k: v for k, v in pairs.items()
                                if S.side_of(k[0]) == cut_side(side) and S.side_of(k[1]) == cut_side(side)})
           for side in ok}
    cells = {name: S.comparison(pairs, boots, cut_side(x), cut_side(y))
             for name, (x, y) in {**WIDTH_RULES, **DESCRIBED}.items() if x in ok and y in ok}
    old = {}
    if all(s in ok for s in OLD_NARROW):
        old["narrow"] = S.comparison(pairs, boots, *OLD_NARROW)
    if all(s in ok for s in OLD_WIDE):
        wp, wb = P.within(pairs, boots)
        old["wide"] = S.comparison(wp, wb, *OLD_WIDE)
    result = {"subjects": {"train": n_train, "new": n_new}, "missing": missing, "loaded": labels,
              "units": {k: int(v[0].shape[2]) for k, v in codes.items()},
              "settings": {"cut": CUT, "folds": S.FOLDS, "fold_seed": S.FOLD_SEED, "boot": S.BOOT,
                           "boot_seed": S.BOOT_SEED},
              "a20": a20, "cells": cells, "old": old,
              "I": interaction(pairs, boots) if all(s in ok for s in RULE_ARMS) else None,
              "pairs": S.flatten(pairs)}
    Path(out).write_text(json.dumps(result, indent=1))
    print("SCORE written", out, flush=True)


# --- the rules (PC) -------------------------------------------------------------------------------------------------


def word(d, words, m=MARGIN):
    more, same, less = words
    if d["point"] >= m and d["lo"] > 0:
        return more
    if abs(d["point"]) < m:
        return same
    if d["point"] <= -m and d["hi"] < 0:
        return less
    return "described"


def gates(sc):
    seeds = {side: len(P.arm(sc["loaded"], side)) for side in ARMS}
    got = {}
    for test, sides in (("narrow", OLD_NARROW), ("wide", OLD_WIDE)):
        cell = sc["old"].get(test)
        for side, key in zip(sides, ("C", "A")):
            got[side] = cell[key]["kernel"]["a"]["median"] if cell else None
    return {"seeds": seeds, "T": {side: seeds[side] >= SEEDS_NEEDED for side in RULE_ARMS},
            "R_X": all(got[s] is not None and abs(got[s] - GATE_RX[s]) <= TOL for s in GATE_RX), "R_X_values": got}


def fmt(s):
    return f"{s['point']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def rules(score_path, summary_path=None, json_path=None):
    sc = json.loads(Path(score_path).read_text())
    g = gates(sc)
    a20, cells = sc["a20"], sc["cells"]
    v = {"gates": g}
    lines = ["Stage 260, part X: the two seed comparisons on one test (rules in causal/stage260/NOTES.md)",
             f"subjects: {sc['subjects']}; missing exports: {sc['missing'] or 'none'}; seeds: {g['seeds']}",
             f"a20: each seed's top {CUT} components predict each other seed's top {CUT} (K', five folds, views "
             f"averaged, median of the ordered pairs); margin {MARGIN} (stage 184's null)", "",
             "gate T (three seeds per rule arm): " + ", ".join(f"{s} {'passes' if ok else 'FAILS'}"
                                                                for s, ok in g["T"].items()),
             f"gate R_X (the old tests reproduce within {TOL}): {'passes' if g['R_X'] else 'FAILS'} ("
             + ", ".join(f"{s} {'missing' if x is None else f'{x:.6f}'} (recorded {GATE_RX[s]:.6f})"
                         for s, x in g["R_X_values"].items()) + ")", ""]
    if not (all(g["T"].values()) and g["R_X"] and sc["I"] is not None and all(k in cells for k in WIDTH_RULES)):
        lines.append("NOT READ: a gate fails")
        v["reading"] = "not read (a gate fails)"
    else:
        for name, (x, y) in WIDTH_RULES.items():
            d = cells[name]["D"]
            w = word(d, W_WORDS)
            lines.append(f"RULE {name}: D = a20({x}) − a20({y}) = {fmt(d)} → {w.upper()} "
                         f"(a20 {x} {a20[x]['a']['median']:.3f}, {y} {a20[y]['a']['median']:.3f})")
            v[name] = {"word": w, "D": d, "a20": {x: a20[x]["a"]["median"], y: a20[y]["a"]["median"]}}
        wi = word(sc["I"], I_WORDS)
        lines.append(f"RULE I: I = [a20(E512) − a20(c512)] − [a20(E20) − a20(C20)] = {fmt(sc['I'])} → {wi.upper()}")
        v["I"] = {"word": wi, "I": sc["I"]}
        v["reading"] = "read"
    lines += ["", "described:"]
    for side, s in a20.items():
        lines.append(f"   a20 {side}: {s['a']['median']:.3f} ({s['a']['min']:.3f}–{s['a']['max']:.3f}); P "
                     f"{s['P']['median']:.3f}; least-reproduced direction {s['last']['median']:.3f}")
    for name, (x, y) in DESCRIBED.items():
        if name in cells:
            extra = f" ({word(cells[name]['D'], W_WORDS)})" if name == "W_AE" else ""
            lines.append(f"   {name}: a20({x}) − a20({y}) = {fmt(cells[name]['D'])}{extra}")
    for test, cell in sc["old"].items():
        x, y = OLD_NARROW if test == "narrow" else OLD_WIDE
        lines.append(f"   old {test} test: a {x} {cell['C']['kernel']['a']['median']:.6f}, {y} "
                     f"{cell['A']['kernel']['a']['median']:.6f}; D {fmt(cell['D'])}")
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
