"""Stage 236 (rules in causal/stage236/NOTES.md, written 16 Dec before this code or any of its results): the 2 mm
20-unit arms of stages 201-228 re-read on the 431 new subjects with stage 219's split (a_new, s, w, a_new - s), each
seed pair's value beside the subject-resampled interval, the validation and test rows also read apart, and each arm's
pooled a (all 1,552 subjects) as a replica gate. No training.

  python rescore236.py score OUT --adni DIR          # cluster, CPU: aggregates only
  python rescore236.py rules SCORE [--summary TXT]   # PC

Stage 219's recon_check.py (f96c11f2fbc5) supplies the pair plans and statistics, through stage 205's copies of
seed_stability.py (daf32adad324) and batches.py (101e156ede24); all are unchanged beside this file. Run with
PYTHONPATH=<stage236>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import batches as B
import recon_check as RC
import seed_stability as S

SEEDS = (42, 1, 2)
P1 = "adni_n4_96_codebatch_predict1_c20_20k"
P0 = "adni_n4_96_codebatch_predict0_c20_20k"
TAGS228 = {"P": "j3_aerecon", "PJ": "j0_aerecon", "PQ": "j3_nores_aerecon"}
EXPORTS = {  # label: export under the cluster's adni/ ({} is the seed); NOTES.md's table
    "C": f"stage131/exports/{P1}_j3_s{{}}.npz",
    "CV": f"stage220/exports/{P1}_j3_v100_s{{}}.npz",
    "AE": "stage157/ae96_u20_s{}/trained.npz",
    "X201": f"stage201/exports/{P1}_j3_imix_s{{}}.npz",
    "L201": f"stage201/exports/{P1}_j3_linhead_s{{}}.npz",
    "Y202": f"stage202/exports/{P1}_j3_taucycle_s{{}}.npz",
    "T196": f"stage196/exports/{P1}_j3_tau03_s{{}}.npz",
    "N205": f"stage205/exports/{P1}_j3_bscale05_s{{}}.npz",
    "W205": f"stage205/exports/{P1}_j3_wd01_s{{}}.npz",
    "D205": f"stage205/exports/{P1}_j3_hdrop02_s{{}}.npz",
    "R206": f"stage206/exports/{P1}_j3_recon_s{{}}.npz",
    "X220": f"stage220/exports/{P1}_j3_xrecon_s{{}}.npz",
    "A222": f"stage222/exports/{P0}_j3_recononly_s{{}}.npz",
    "E222": f"stage222/exports/{P0}_j3_aeenc_s{{}}.npz",
    "A222k": f"stage222/exports_10k/{P0}_j3_recononly_s{{}}_step10k.npz",
    "E222k": f"stage222/exports_10k/{P0}_j3_aeenc_s{{}}_step10k.npz",
    **{f"{x}228": f"stage228/exports/{P0}_{t}_s{{}}.npz" for x, t in TAGS228.items()},
    **{f"{x}228k": f"stage228/exports_10k/{P0}_{t}_s{{}}_step10k.npz" for x, t in TAGS228.items()},
    **{f"{x}228b": f"stage228/exports_best/{P0}_{t}_s{{}}_best.npz" for x, t in TAGS228.items()},
}
ARMS = tuple(EXPORTS)
NAMES = {"C": "stage 131's recipe (A100)", "CV": "the recipe on V100 (stage 220)", "AE": "ae20 (stage 157)",
         "X201": "i-Mix", "L201": "a linear code head", "Y202": "a cycling temperature", "T196": "temperature .3",
         "N205": "channels halved", "W205": "weight decay .1", "D205": "head dropout .2",
         "R206": "own-scan reconstruction", "X220": "cross-view reconstruction", "A222": "reconstruction on C's network",
         "E222": "InfoNCE on the autoencoder's encoder", "A222k": "A222 at step 10,000", "E222k": "E222 at step 10,000",
         "P228": "the autoencoder's encoder and loss on C's pipeline", "PJ228": "P228 without the moves",
         "PQ228": "P228 without the residual channel", "P228k": "P228 at step 10,000",
         "PJ228k": "PJ228 at step 10,000", "PQ228k": "PQ228 at step 10,000",
         "P228b": "P228 at its best validation checkpoint", "PJ228b": "PJ228 at its best validation checkpoint",
         "PQ228b": "PQ228 at its best validation checkpoint"}
READOUT = RC.READOUT  # K'
STATS = ("a_new", "s", "w", "scan")  # scan: a_new - s
STAT_NAMES = {"a_new": "a_new", "s": "s", "w": "w", "scan": "a_new - s"}
MARGINS = {"a_new": 0.03, "s": 0.03, "scan": 0.03, "w": 0.035}  # stage 219's simulation (NOTES.md)
GATE_TOL = 0.002
GATE_G = {  # stage 219's score.json: the new subjects
    "C": {"a_new": 0.658262, "s": 0.565616, "w": 0.736744},
    "R206": {"a_new": 0.685317, "s": 0.505405, "w": 0.589111},
    "AE": {"a_new": 0.841767, "s": 0.512983, "w": 0.522297},
}
POOLED = {  # each stage's reported pooled a (median over ordered pairs, all subjects; score.json)
    "C": 0.723885, "CV": 0.733219, "AE": 0.887425, "X201": 0.684993, "L201": 0.651848, "Y202": 0.672383,
    "T196": 0.794930, "N205": 0.625697, "W205": 0.753918, "D205": 0.725641, "R206": 0.774543, "X220": 0.738247,
    "A222": 0.715304, "E222": 0.743810, "A222k": 0.588586, "E222k": 0.769924,
}
MIN_SEEDS = 2  # gate T
LEVELS = (0.9, 0.5)  # stage 184's shared-direction counts
SELECTION = 0.03  # the selection check (described)
CONTRASTIVE_LAST = ("C", "CV", "X201", "L201", "Y202", "T196", "N205", "W205", "D205", "R206", "X220", "E222")
SELECTED = ("AE", "P228b", "PJ228b", "PQ228b")  # checkpoints chosen on the validation rows
SUBSETS = ("all", "val", "test")
MARGIN_E = 0.03  # rule E: each stage's margin
RULE_S = {  # rule E, rule S comparisons: (arm, reference) -> (stage's rule, earlier verdict, earlier D)
    ("AE", "C"): ("184 S", "agree more", 0.164),  # stage 184: "autoencoder more stable"
    ("X201", "C"): ("201 S", "agree less", -0.039),
    ("L201", "C"): ("201 S", "agree less", -0.072),
    ("Y202", "C"): ("202 S", "agree less", -0.052),
    ("N205", "C"): ("205 S", "agree less", -0.098),
    ("W205", "C"): ("205 S", "agree more", 0.030),
    ("D205", "C"): ("205 S", "no difference beyond seed noise", 0.002),
    ("R206", "C"): ("206 S", "agree more", 0.051),
    ("X220", "CV"): ("220 S", "no difference beyond seed noise", 0.005),
    ("R206", "CV"): ("220 S", "agree more", 0.041),
}
S_WORDS = {"more": "agree more", "less": "agree less", "level": "no difference beyond seed noise",
           "unresolved": "unresolved"}
EARLIER_222 = {"O": "not", "N": "not",
               "reading": "neither swap moves agreement: it sits in what both arms keep from C, or in how network and "
                          "objective combine"}
DESCRIBED = (("T196", "C"), ("CV", "C"), ("W205", "CV"), ("AE", "CV"), ("A222", "C"), ("E222", "C"),
             ("A222", "CV"), ("E222", "CV"), ("A222", "AE"), ("E222", "AE"), ("A222k", "A222"), ("E222k", "E222"),
             ("P228", "CV"), ("P228", "AE"), ("PJ228", "P228"), ("PQ228", "P228"), ("PJ228", "CV"), ("PQ228", "CV"),
             ("P228k", "P228"), ("PJ228k", "PJ228"), ("PQ228k", "PQ228"), ("P228b", "P228"), ("PJ228b", "PJ228"),
             ("PQ228b", "PQ228"))
COMPARISONS = tuple(RULE_S) + DESCRIBED
OWN_REFERENCE = (("X201", "C"), ("L201", "C"), ("Y202", "C"), ("N205", "C"), ("W205", "C"), ("D205", "C"),
                 ("R206", "C"), ("R206", "CV"), ("X220", "CV"), ("A222", "CV"), ("E222", "CV"), ("P228", "CV"),
                 ("PJ228", "P228"), ("PQ228", "P228"))  # each arm against its stage's reference (the set's reading)
AE_TARGET = (3, 4, 5)  # rule H readings of AE - C under which ae20 stops serving as an agreement target


OPTIONAL = tuple(x for x in ARMS if "228" in x)  # stage 228's arms: training when the rules were written
NEVER = ("Y202_s42",)  # never exported (stage 202)


def paths(root):
    root = Path(root)
    return {f"{x}_s{s}": root / EXPORTS[x].format(s) for x in ARMS for s in SEEDS}


def expected(optional=False):
    """Export paths under adni/ that the job needs (optional=True: stage 228's, scored when present)."""
    return [EXPORTS[x].format(s) for x in ARMS for s in SEEDS
            if (x in OPTIONAL) == optional and f"{x}_s{s}" not in NEVER]


def split_sizes(paths_):
    """(training, validation, test) subjects, the same in every export that exists."""
    sizes = set()
    for path in paths_.values():
        if Path(path).exists():
            with np.load(path) as d:
                sizes.add((len(d["ids_train"]), len(d["ids_val"]), len(d["ids_test"])))
    if len(sizes) != 1:
        raise SystemExit(f"gate T fails: the exports' split sizes differ: {sorted(sizes)}")
    return sizes.pop()


def members(labels, arm):
    return [k for k in labels if S.side_of(k) == arm]


# --- scoring on several row sets from one cross-fit --------------------------------------------------------------------


def plan_split(codes, plan, folds, subsets, readouts=S.READOUTS, log=False):
    """seed_stability.plan_pairs scored on several row sets from the same cross-fitted predictions. subsets: {name:
    (rows, counts)}, rows indexing the codes' subjects and counts (B, len(rows)) resampling within them. Returns {name:
    (pairs, boots)}; with every row and S.counts_of(n) it is plan_pairs exactly."""
    main = "kernel" if "kernel" in readouts else readouts[0]
    out = {name: ({}, {}) for name in subsets}
    t0 = time.time()
    for i, targets in plan.items():
        per_view = {}
        for v, view in enumerate(S.VIEWS[: codes[i].shape[0]]):
            per_view[view] = S.cross_fit(codes[i][v], [codes[j][v] for j in targets], folds, readouts)
        for t, j in enumerate(targets):
            for name, (rows, counts) in subsets.items():
                rec, bs = {}, []
                for view, fitted in per_view.items():
                    y, p = fitted[t]
                    y, p = y[rows], {ro: p[ro][rows] for ro in readouts}
                    rec[view] = {ro: S.scores(y, p[ro]) for ro in readouts}
                    if counts is not None:
                        bs.append(S.boot_a(y, p[main], counts))
                out[name][0][(i, j)] = rec
                if counts is not None:
                    out[name][1][(i, j)] = np.mean(bs, axis=0)
        if log:
            print(f"{time.time() - t0:7.0f}s {i} -> {len(targets)} targets", flush=True)
    return out


# --- statistics (cluster) ----------------------------------------------------------------------------------------------


def interval(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def pair_key(i, j, kind):
    """w: the seed; a_new and s: the unordered pair of seeds."""
    si, sj = RC.seed_of(i), RC.seed_of(j)
    return si if kind == "w" else "-".join(sorted((si, sj), key=int))


def unordered(pairs, kind):
    groups = {}
    for (i, j), rec in pairs.items():
        groups.setdefault(pair_key(i, j, kind), []).append(S.view_mean(rec, READOUT))
    return {k: float(np.mean(v)) for k, v in sorted(groups.items())}


def directions(pairs, level):
    """Stage 184's count: per pair the target directions whose explained share is at least level (views averaged);
    the median over pairs."""
    vals = [float(np.mean([np.sum(np.asarray(rec[v][READOUT]["spectrum"]) >= level) for v in rec]))
            for rec in pairs.values()]
    return float(np.median(vals))


def stat_block(pairs, boots, kind):
    """One statistic of one arm: the median with its interval (stage 219's described values beside it), every ordered
    pair's value with its own interval, the unordered pairs (w: the seeds) and the direction counts."""
    row = RC.described(pairs)
    row["lo"], row["hi"] = interval(RC.boot_median(boots))
    row["pairs"] = {}
    for (i, j), rec in pairs.items():
        lo, hi = interval(boots[(i, j)])
        row["pairs"][f"{RC.seed_of(i)}->{RC.seed_of(j)}"] = {"value": S.view_mean(rec, READOUT), "lo": lo, "hi": hi}
    row["unordered"] = unordered(pairs, kind)
    row["directions"] = {str(level): directions(pairs, level) for level in LEVELS}
    return row


def arm_stats(sets):
    """a_new, s, w, a_new - s and s / w of one arm from its pair sets (recon_check.cross_sets)."""
    row = {k: stat_block(*sets[k], k) for k in ("a_new", "s", "w")}
    b_new, b_s, b_w = (RC.boot_median(sets[k][1]) for k in ("a_new", "s", "w"))
    lo, hi = interval(b_new - b_s)
    common = sorted(set(row["a_new"]["unordered"]) & set(row["s"]["unordered"]))
    row["scan"] = {"median": row["a_new"]["median"] - row["s"]["median"], "lo": lo, "hi": hi,
                   "unordered": {k: row["a_new"]["unordered"][k] - row["s"]["unordered"][k] for k in common}}
    row["s_over_w"] = RC.ratio(row["s"]["median"], row["w"]["median"], b_s, b_w)
    return row


def separate(x_vals, ref_vals):
    """Every value of the arm on the same side of every value of the reference."""
    x_vals, ref_vals = list(x_vals), list(ref_vals)
    if not x_vals or not ref_vals:
        return False
    return min(x_vals) > max(ref_vals) or max(x_vals) < min(ref_vals)


def compare_arms(sets, stats, x, ref):
    """D = x - ref for each statistic, with its interval from the shared resamples, and whether the seeds separate."""
    out = {k: S.compare(*sets[x][k], *sets[ref][k], readout=READOUT) for k in ("a_new", "s", "w")}
    bx = RC.boot_median(sets[x]["a_new"][1]) - RC.boot_median(sets[x]["s"][1])
    br = RC.boot_median(sets[ref]["a_new"][1]) - RC.boot_median(sets[ref]["s"][1])
    out["scan"] = S.summary(out["a_new"]["point"] - out["s"]["point"], bx - br)
    for k in STATS:
        xv, rv = stats[x][k]["unordered"].values(), stats[ref][k]["unordered"].values()
        out[k]["seeds_separate"] = separate(xv, rv)
        out[k]["seed_values"] = [len(xv), len(rv)]
    return out


def new_stats(pairs, boots, arms):
    sets = {x: RC.cross_sets(pairs, boots, x) for x in arms}
    sets = {x: st for x, st in sets.items() if st["s"][0] and st["w"][0] and st["a_new"][0]}
    stats = {x: arm_stats(st) for x, st in sets.items()}
    deltas = {f"{x}-{ref}": compare_arms(sets, stats, x, ref) for x, ref in COMPARISONS if x in sets and ref in sets}
    return {"arms": stats, "deltas": deltas}


def pooled(codes, arms, n):
    """Each arm's pooled a: all subjects, every ordered pair within the arm (stage 184's design; no resamples)."""
    plan = {i: [j for j in members(codes, x) if j != i] for x in arms for i in members(codes, x)}
    pairs, _, _ = S.plan_pairs(codes, plan, S.fold_list(n), None, S.READOUTS, log=True)
    out = {}
    for x in arms:
        vals = {f"{RC.seed_of(i)}->{RC.seed_of(j)}": S.view_mean(rec, READOUT) for (i, j), rec in pairs.items()
                if S.side_of(i) == x}
        out[x] = {"median": float(np.median(list(vals.values()))), "pairs": vals}
    return out


def ae20_training(root):
    """ae20's chosen epoch per view and seed (training.json; aggregates)."""
    out = {}
    for s in SEEDS:
        path = Path(root) / "stage157" / f"ae96_u20_s{s}" / "training.json"
        if not path.exists():
            out[str(s)] = None
            continue
        views = json.loads(path.read_text())["views"]
        out[str(s)] = {v: {k: r[k] for k in ("epoch", "validation_loss", "epochs_run", "stopped")}
                       for v, r in views.items()}
    return out


def score(out, adni):
    root = Path(adni)
    paths_ = paths(root)
    codes, missing, (n_train, n_new) = B.load(paths_)
    sizes = split_sizes(paths_)
    if sizes[0] != n_train or sizes[1] + sizes[2] != n_new:
        raise SystemExit(f"gate T fails: split sizes {sizes} against {n_train} training and {n_new} new subjects")
    n_val, n_test = sizes[1], sizes[2]
    seeds = {x: members(codes, x) for x in ARMS}
    read = [x for x in ARMS if len(seeds[x]) >= MIN_SEEDS]
    result = {"subjects": {"train": n_train, "val": n_val, "test": n_test}, "missing": missing,
              "loaded": sorted(codes), "read": read, "seeds": {x: len(v) for x, v in seeds.items()}}
    print(f"loaded {len(codes)} exports; arms read {read}; missing {missing}; {n_train} training, {n_val} validation, "
          f"{n_test} test subjects", flush=True)
    Path(out).write_text(json.dumps(result, indent=1))
    labels = [k for x in read for k in seeds[x]]
    whole = {k: np.concatenate(codes[k], axis=1) for k in labels}
    result["pooled"] = pooled(whole, read, n_train + n_new)
    Path(out).write_text(json.dumps(result, indent=1))
    print("pooled: " + ", ".join(f"{x} {r['median']:.6f}" for x, r in result["pooled"].items()), flush=True)
    new = RC.with_swaps({k: np.ascontiguousarray(codes[k][1]) for k in labels})
    rows = {"all": np.arange(n_new), "val": np.arange(n_val), "test": np.arange(n_val, n_new)}
    split = plan_split(new, RC.cross_plan(labels, read), S.fold_list(n_new),
                       {name: (r, S.counts_of(len(r))) for name, r in rows.items()}, log=True)
    result["new"] = {name: new_stats(*split[name], read) for name in SUBSETS}
    result["pairs_new"] = S.flatten(split["all"][0])
    Path(out).write_text(json.dumps(result, indent=1))
    allrows = result["new"]["all"]["arms"]
    print("new subjects: " + ", ".join(f"{x} a_new {r['a_new']['median']:.6f} s {r['s']['median']:.6f} w "
                                       f"{r['w']['median']:.6f}" for x, r in allrows.items() if x in GATE_G),
          flush=True)
    result["ae20_training"] = ae20_training(root)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)
    return 0


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def verdict(d, m):
    """NOTES.md's wording: more, less, level, unresolved."""
    if d["point"] >= m and d["lo"] > 0:
        return "more"
    if d["point"] <= -m and d["hi"] < 0:
        return "less"
    if abs(d["point"]) < m:
        return "level"
    return "unresolved"


def verdict_on(d, delta, margin, side):
    """Stage 222's rule O (side A) or N (side E), copied from remedies222.verdict."""
    if d["point"] >= margin and d["lo"] > 0:
        if delta["point"] > -margin:
            return "all of it"
        if delta["point"] <= -margin and delta["hi"] < 0:
            return "part of it"
        return "described"
    if abs(d["point"]) < margin:
        return "not"
    if side == "E" and d["point"] <= -margin and d["hi"] < 0:
        return "agrees less"
    return "described"


def reading_222(o, n):
    """Stage 222's two rules read together, copied from remedies222.reading."""
    if o == "part of it" and n == "part of it":
        return "both carry part: the objective and the network both contribute (shares described, not added)"
    if o in ("all of it", "part of it") and n in ("not", "agrees less"):
        return f"the gap is the objective's ({o})"
    if o == "not" and n in ("all of it", "part of it"):
        return f"the gap is the network's ({n})"
    if o == "not" and n == "not":
        return EARLIER_222["reading"]
    return f"described as it comes (O {o}; N {n})"


def verdict_p(d, delta, margin):
    """Stage 228's rule P, copied from remedies228.verdict_p."""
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
    """Stage 228's rules J and Q, copied from remedies228.verdict_piece."""
    if d["point"] >= margin and d["lo"] > 0:
        return "the piece lowers agreement"
    if abs(d["point"]) < margin:
        return "not the piece"
    if d["point"] <= -margin and d["hi"] < 0:
        return "the piece raises agreement"
    return "described"


def rule_h(vs, vscan, vw):
    """NOTES.md's rule H table (number, name), checked in order."""
    if vs == "more":
        return (2, "more reproduced of a smaller shared content") if vw == "less" else \
            (1, "more of the shared content reproduced")
    if vs == "less":
        return (3, "shared content traded for scan-specific agreement") if vscan == "more" else \
            (4, "less of the shared content reproduced")
    if vs == "level":
        return {"more": (5, "more scan-specific agreement only"), "less": (6, "less scan-specific agreement only"),
                "level": (7, "no difference in either part")}.get(vscan, (8, "unresolved"))
    return (8, "unresolved")


def flags(d, v, stat, provisional):
    out = []
    if v in ("more", "less") and not d.get("seeds_separate", False):
        out.append("seed-sensitive")
    if stat in provisional:
        out.append("provisional")
    return out


def fmt(d):
    return f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def fmt_stat(row):
    """The point and half the width of its subject-resampled interval: stage 184's resampled a sits below the point
    (resampled rows repeat; about .015 at 431 subjects and 20 units), so the percentile interval can miss its point."""
    return f"{row['median']:.3f} ±{(row['hi'] - row['lo']) / 2:.3f}"


def span_line(row, word="seed pairs"):
    vals = list(row["unordered"].values())
    if len(vals) < 2:
        return f"one value: {word} cannot spread"
    span, width = max(vals) - min(vals), row["hi"] - row["lo"]
    return f"{word} span {span:.3f}, {span / width:.1f} times the interval's width" if width > 0 else \
        f"{word} span {span:.3f}"


def read_comparison(delta, provisional):
    """Each statistic's verdict and flags, and rule H's reading, for one comparison."""
    v = {k: verdict(delta[k], MARGINS[k]) for k in STATS}
    number, name = rule_h(v["s"], v["scan"], v["w"])
    return {"verdicts": v, "flags": {k: flags(delta[k], v[k], k, provisional) for k in STATS},
            "H": number, "H_name": name}


def comparison_line(key, delta, read):
    parts = []
    for k in STATS:
        f = read["flags"][k]
        sep = ("seeds separate" if delta[k]["seeds_separate"] else "seeds overlap") + \
            ", {} vs {} values".format(*delta[k].get("seed_values", ["?", "?"]))
        parts.append(f"D({STAT_NAMES[k]}) {fmt(delta[k])} {read['verdicts'][k]}"
                     + (f" ({', '.join(f)})" if f else "") + f" [{sep}]")
    return f"   {key}: H{read['H']} {read['H_name'].upper()}\n      " + "\n      ".join(parts)


def gates(sc):
    """Gate T, G and P (NOTES.md)."""
    out = {"lines": []}
    arms = sc.get("new", {}).get("all", {}).get("arms", {})
    too_few = [x for x, n in sc["seeds"].items() if 0 < n < MIN_SEEDS]
    absent = [x for x, n in sc["seeds"].items() if n == 0]
    out["T"] = bool(arms) and "pooled" in sc
    out["lines"].append(f"gate T (same subjects in every export; scored): {'passes' if out['T'] else 'FAILS'}; "
                        f"fewer than {MIN_SEEDS} seeds: {too_few or 'none'}; absent: {absent or 'none'}")
    g_rows, g_ok = [], out["T"]
    for x, want in GATE_G.items():
        for k, v in want.items():
            got = arms.get(x, {}).get(k, {}).get("median")
            ok = got is not None and abs(got - v) <= GATE_TOL
            g_ok = g_ok and ok
            g_rows.append(f"{x} {k} {got if got is None else round(got, 6)} ({v})")
    out["G"] = g_ok
    out["lines"].append(f"gate G (stage 219's new-subject values within {GATE_TOL}): {'passes' if g_ok else 'FAILS'} "
                        f"({'; '.join(g_rows)})")
    out["P"], p_rows = {}, []
    for x, r in sc.get("pooled", {}).items():
        want = POOLED.get(x)
        if want is None:
            out["P"][x] = "not checked"
        else:
            out["P"][x] = "passes" if abs(r["median"] - want) <= GATE_TOL else "FAILS"
        p_rows.append(f"{x} {r['median']:.6f}" + ("" if want is None else f" ({want:.6f})") + f" {out['P'][x]}")
    out["lines"].append(f"gate P (pooled a against each stage's report, within {GATE_TOL}): " + "; ".join(p_rows))
    return out


def rule_e(deltas, read_arms, provisional):
    """Each earlier verdict re-read on a_new (rule S, O, N, P, J, Q) with stands or changes."""
    lines, out = [], {}
    for (x, ref), (rule, earlier, d_old) in RULE_S.items():
        key = f"{x}-{ref}"
        if key not in deltas or x not in read_arms or ref not in read_arms:
            lines.append(f"   {x} - {ref} ({rule}): not read (an arm is missing or failed gate P)")
            continue
        d = deltas[key]["a_new"]
        now = S_WORDS[verdict(d, MARGIN_E)]
        fl = flags(d, verdict(d, MARGIN_E), "a_new", provisional)
        status = "stands" if now == earlier else "changes"
        out[key] = {"rule": rule, "earlier": earlier, "now": now, "status": status, "flags": fl}
        lines.append(f"   {x} - {ref} ({rule}): earlier {earlier} ({d_old:+.3f}, pooled); now {now} "
                     f"(D(a_new) {fmt(d)}{', ' + ', '.join(fl) if fl else ''}) -> {status.upper()}")
    have = lambda *ks: all(k in deltas for k in ks) and all(  # noqa: E731
        a in read_arms for k in ks for a in k.split("-"))
    if have("A222-CV", "A222-AE", "E222-CV", "E222-AE"):
        o = verdict_on(deltas["A222-CV"]["a_new"], deltas["A222-AE"]["a_new"], MARGIN_E, "A")
        n = verdict_on(deltas["E222-CV"]["a_new"], deltas["E222-AE"]["a_new"], MARGIN_E, "E")
        r = reading_222(o, n)
        st = {k: ("stands" if now == EARLIER_222[k] else "changes") for k, now in (("O", o), ("N", n), ("reading", r))}
        out["222"] = {"O": o, "N": n, "reading": r, "status": st}
        lines += [f"   A222 (222 O): earlier {EARLIER_222['O']}; now {o} (D_A {fmt(deltas['A222-CV']['a_new'])}, "
                  f"Δ_A {fmt(deltas['A222-AE']['a_new'])}) -> {st['O'].upper()}",
                  f"   E222 (222 N): earlier {EARLIER_222['N']}; now {n} (D_E {fmt(deltas['E222-CV']['a_new'])}, "
                  f"Δ_E {fmt(deltas['E222-AE']['a_new'])}) -> {st['N'].upper()}",
                  f"   stage 222 together: now {r} -> {st['reading'].upper()}"]
    else:
        lines.append("   stage 222 (O, N): not read (an arm is missing or failed gate P)")
    if have("P228-CV", "P228-AE"):
        p = verdict_p(deltas["P228-CV"]["a_new"], deltas["P228-AE"]["a_new"], MARGIN_E)
        pieces = {}
        for name, x in (("J", "PJ228"), ("Q", "PQ228")):
            if have(f"{x}-P228"):
                v = verdict_piece(deltas[f"{x}-P228"]["a_new"], MARGIN_E)
                pieces[name] = v if p.startswith("the pipeline,") else f"described ({v}; rule P does not read the pipeline)"
        out["228"] = {"P": p, **pieces, "earlier": "pending"}
        lines.append(f"   P228 (228 P): no earlier verdict (stage 228 not read); now {p} "
                     f"(D_P {fmt(deltas['P228-CV']['a_new'])}, Δ_P {fmt(deltas['P228-AE']['a_new'])})")
        for name, v in pieces.items():
            lines.append(f"   228 {name}: now {v}")
    else:
        lines.append("   stage 228 (P, J, Q): not read (its exports are missing)")
    return out, lines


def arm_lines(x, row, pool):
    out = [f"   {x} ({NAMES.get(x, x)}): pooled a {pool:.3f}" if pool is not None else f"   {x} ({NAMES.get(x, x)})"]
    for k in ("a_new", "s", "w"):
        r = row[k]
        pairs = ", ".join(f"{p} {v['value']:.3f} ±{(v['hi'] - v['lo']) / 2:.3f}" for p, v in r["pairs"].items())
        unord = ", ".join(f"{p} {v:.3f}" for p, v in r["unordered"].items())
        out.append(f"      {STAT_NAMES[k]} {fmt_stat(r)} ({span_line(r, 'seeds' if k == 'w' else 'seed pairs')}); "
                   f"P {r['P']:.3f}; directions >= .9 "
                   f"{r['directions']['0.9']:.1f}, >= .5 {r['directions']['0.5']:.1f}"
                   f"\n         {'seeds' if k == 'w' else 'unordered pairs'}: {unord}"
                   + ("" if k == "w" else f"\n         ordered pairs: {pairs}")
                   + (f"\n         per seed (with its interval): {pairs}" if k == "w" else ""))
    out.append(f"      a_new - s {fmt_stat(row['scan'])}; unordered pairs: "
               + ", ".join(f"{p} {v:.3f}" for p, v in row["scan"]["unordered"].items())
               + f"; s / w {row['s_over_w']['point']:.3f} [{row['s_over_w']['lo']:.3f}, {row['s_over_w']['hi']:.3f}]")
    return out


def selection(sc, read_arms):
    """The selection check (described): each arm's a_new on the validation rows minus on the test rows."""
    val, test = sc["new"]["val"]["arms"], sc["new"]["test"]["arms"]
    gap = {x: val[x]["a_new"]["median"] - test[x]["a_new"]["median"] for x in read_arms if x in val and x in test}
    base = [gap[x] for x in CONTRASTIVE_LAST if x in gap]
    ref = float(np.median(base)) if base else None
    out = {"gap": gap, "contrastive_last_median": ref, "flagged": []}
    for x in SELECTED:
        if x in gap and ref is not None and gap[x] - ref >= SELECTION:
            out["flagged"].append(x)
    return out


def rules(score_path, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    lines = ["Stage 236: the 2 mm 20-unit arms of stages 201-228 re-read on the 431 new subjects with stage 219's split "
             "(rules in causal/stage236/NOTES.md)",
             f"subjects {sc['subjects']}; missing exports: {sc['missing'] or 'none'}",
             "margins: " + ", ".join(f"{STAT_NAMES[k]} {MARGINS[k]}" for k in STATS) + f"; rule E {MARGIN_E}"]
    g = gates(sc)
    lines += g["lines"]
    out = {"gate_T": g["T"], "gate_G": g["G"], "gate_P": g["P"]}
    if not (g["T"] and g["G"]):
        lines.append("gate T or G fails: nothing is read")
        return finish(lines, out, summary_path)
    read_arms = [x for x in sc["read"] if g["P"].get(x) != "FAILS"]
    failed = [x for x in sc["read"] if g["P"].get(x) == "FAILS"]
    if failed:
        lines.append(f"not read (gate P fails): {failed}")
    deltas = {k: v for k, v in sc["new"]["all"]["deltas"].items() if all(a in read_arms for a in k.split("-"))}
    provisional = []
    if "CV-C" in deltas:
        cc = deltas["CV-C"]
        provisional = [k for k in STATS if abs(cc[k]["point"]) >= MARGINS[k]]
        lines.append("C - CV (one real draw of seed noise): " + ", ".join(
            f"{STAT_NAMES[k]} {-cc[k]['point']:+.3f}" for k in STATS)
            + (f" -> PROVISIONAL: {[STAT_NAMES[k] for k in provisional]}" if provisional else " -> within the margins"))
    else:
        lines.append("C - CV: not available (C or CV not read); no provisional check")
    out["provisional"] = provisional
    e, e_lines = rule_e(deltas, read_arms, provisional)
    out["E"] = e
    lines += ["", "RULE E (each earlier verdict on agreement, re-read on a_new):"] + e_lines
    h = {key: read_comparison(d, provisional) for key, d in deltas.items()}
    out["H"] = {k: {"H": v["H"], "name": v["H_name"], "verdicts": v["verdicts"], "flags": v["flags"]}
                for k, v in h.items()}
    lines += ["", "RULE H (where each difference lies; D = arm - reference on the new subjects):"]
    ruled = [f"{x}-{r}" for x, r in COMPARISONS if f"{x}-{r}" in deltas]
    for key in ruled:
        lines.append(comparison_line(key, deltas[key], h[key]))
    fixes = [f"{x}-{r}" for x, r in OWN_REFERENCE if f"{x}-{r}" in h and h[f"{x}-{r}"]["H"] == 1]
    ae_h = h.get("AE-C", {}).get("H")
    out["fixes"], out["AE_C_H"] = fixes, ae_h
    lines += ["", "READING FOR THE SET:",
              "   arms reading 1 against their stage's reference (a fix for the seed problem in the shared content): "
              + (", ".join(fixes) if fixes else "none: no recipe change tried in stages 201-228 fixes it"),
              f"   AE - C reads H{ae_h}: " + ("propose that ae20 stop serving as an agreement target"
                                             if ae_h in AE_TARGET else "ae20's role as a target is not changed by rule H"),
              "   propose that section 8's rows built on pooled a carry this stage's new-subject values"]
    arms = sc["new"]["all"]["arms"]
    lines += ["", "PER ARM (new subjects; median ± half its subject-resampled interval's width; each seed pair beside it, "
                  "with its own ±):"]
    for x in ARMS:
        if x in arms and x in read_arms:
            lines += arm_lines(x, arms[x], sc["pooled"].get(x, {}).get("median"))
    sel = selection(sc, read_arms)
    out["selection"] = sel
    lines += ["", "VALIDATION (275) AGAINST TEST (156) ROWS (described; same predictions; ± within each set):"]
    val, test = sc["new"]["val"]["arms"], sc["new"]["test"]["arms"]
    for x in ARMS:
        if x in val and x in test and x in read_arms:
            lines.append(f"   {x}: " + "; ".join(
                f"{STAT_NAMES[k]} val {fmt_stat(val[x][k])} test {fmt_stat(test[x][k])}" for k in ("a_new", "s", "w"))
                + f"; a_new val - test {sel['gap'].get(x, float('nan')):+.3f}")
    ref = sel["contrastive_last_median"]
    lines.append(f"   selection check: median val - test over the last-step contrastive arms "
                 f"{'n/a' if ref is None else f'{ref:+.3f}'}; "
                 + ", ".join(f"{x} {sel['gap'][x]:+.3f}" for x in SELECTED if x in sel["gap"])
                 + (f" -> FLAGGED (by at least {SELECTION}): {sel['flagged']}" if sel["flagged"] else
                    f" -> none by {SELECTION} or more: the 431-subject reading stands"))
    if "AE" in sel["flagged"]:
        td = sc["new"]["test"]["deltas"]
        lines.append("   comparisons with ae20 on the test rows (described):")
        for key in [k for k in td if "AE" in k.split("-") and all(a in read_arms for a in k.split("-"))]:
            lines.append("      " + comparison_line(key, td[key], read_comparison(td[key], provisional)).strip())
    tr = sc.get("ae20_training") or {}
    lines += ["", "AE20 TRAINING (described; training.json):"]
    for s, views in tr.items():
        if views is None:
            lines.append(f"   seed {s}: training.json missing")
            continue
        lines.append(f"   seed {s}: " + "; ".join(f"{v} epoch {r['epoch']} of {r['epochs_run']} ({r['stopped']}), "
                                                f"validation loss {r['validation_loss']:.5f}" for v, r in views.items()))
    return finish(lines, out, summary_path)


def finish(lines, out, summary_path):
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
        Path(summary_path).with_suffix(".json").write_text(json.dumps(out, indent=1))
    return 0


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("score")
    q.add_argument("out")
    q.add_argument("--adni", required=True)
    q = sub.add_parser("rules")
    q.add_argument("score")
    q.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        return score(a.out, a.adni)
    return rules(a.score, a.summary)


if __name__ == "__main__":
    raise SystemExit(main())
