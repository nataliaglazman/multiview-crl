"""Stage 226 (rules in causal/stage226/NOTES.md, written 16 Dec 2026 after a stand-in noise check on simulated data and
before any ADNI result): planted links on stage 225's graph.

Stage 225's 32 box nodes (each box's first shared T1-FLAIR direction, stage 218's 160,000-step codes), its subjects
(complete cases), tiers and PC are rebuilt and checked equal to stage 225's (gate G1). Then one planted tier-2 outcome
at a time is added to the real graph and PC runs again. Its cause is set: a box in the graph ("in"), a box left out of
the graph ("out": box 214 and a seeded sample of the others), age ("age") or nothing ("null"), at six strengths (the
sample R2 of the outcome on its cause). Last, the real graph is found again on random 80% subsamples of the subjects.

Reused unchanged: stage 225's score225 (first_direction, seed_stability, align, clinical_table, box_cognition, the
tiers, seeds, alpha and box count; run_pc is copied here with the planted node put in tier 2, and the test checks the
copy equal to it without that node), stage 221's score221 (load_export), stage 156's region_adni, stage 179's
score179 (subjects_156).

    python score226.py OUT.json --codes DIR --work WORK --bank BANK --stage225 SCORE225_JSON [--exports156 ...]
        [--jobs 30]
    python score226.py rules OUT.json [--summary TXT]

Everything in OUT.json is an aggregate (rates, counts, node names, correlations); no per-subject value leaves the job.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import score225 as S225

SEEDS = S225.SEEDS
STRENGTHS = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16)
REPEATS = {"in": 4, "out": 4, "age": 64, "null": 192}
REPEATS_MTL = 16  # box 214's own repeats per seed and strength ("out")
MTL_BOX = 214
LEFT_OUT = 31  # seeded sample of the boxes outside the graph, besides box 214
RESAMPLES = 100
SUBSAMPLE = 0.8  # share of the subjects in each resample, drawn without replacement
SEED = 226
PLANTED = "planted"
CODE = {"in": 1, "out": 2, "age": 3, "null": 4, "resample": 5}
HIT = 0.80  # R226a and R226c: a strength detects when at least this share of runs finds the link
FALSE = 0.05  # R226b: null and age-only outcomes (pooled over strengths) linked to a box in at most this share of runs
WRONG = 0.10  # R226b: a planted box link named with another box in at most this share of runs, from s80 up
ROBUST, FRAGILE = 0.70, 0.50  # R226d
TIER0 = ("age", "male", "apoe4")
QUICK = {"repeats": {"in": 1, "out": 1, "age": 2, "null": 4}, "repeats_mtl": 2, "resamples": 3}  # the PC stand-in test only


# --- PC with the planted node -----------------------------------------------------------------------------------------


def tier_of(name):
    return 2 if name == PLANTED else S225.tier_of(name)


def run_pc(data, names, alpha=S225.ALPHA):
    """score225.run_pc, unchanged but for the planted node's tier (2). Returns the adjacency set and the edge marks."""
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    nodes = [GraphNode(f"X{i + 1}") for i in range(len(names))]
    bk = BackgroundKnowledge()
    for node, name in zip(nodes, names):
        bk.add_node_to_tier(node, tier_of(name))
    bk.forbid_within_tier(0)
    z = (data - data.mean(0)) / data.std(0)
    cg = pc(z, alpha, "fisherz", stable=True, background_knowledge=bk, show_progress=False)
    g = cg.G.graph
    adj, edges = set(), []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if g[i, j] != 0 or g[j, i] != 0:
                adj.add(frozenset((names[i], names[j])))
                mark = "->" if (g[i, j] == -1 and g[j, i] == 1) else "<-" if (g[i, j] == 1 and g[j, i] == -1) else "--"
                edges.append([names[i], mark, names[j]])
    return adj, edges


# --- planted outcomes -------------------------------------------------------------------------------------------------


def standardize(x):
    x = np.asarray(x, np.float64)
    return (x - x.mean()) / x.std()


def plant(parent, strength, rng, n=None):
    """sqrt(strength) * parent + sqrt(1 - strength) * noise, both standardized and the noise made orthogonal to the
    parent in the sample, so the sample R2 of the outcome on its parent is exactly `strength`. The noise depends on
    nothing else, so the outcome is independent of every other node given its parent. parent None: noise alone."""
    n = len(parent) if parent is not None else n
    e = rng.standard_normal(n)
    if parent is None:
        return standardize(e)
    p = standardize(parent)
    e = e - e.mean()
    e = standardize(e - (e @ p) / (p @ p) * p)
    return math.sqrt(strength) * p + math.sqrt(1.0 - strength) * e


def partial_r2(x, y, z):
    """Squared partial correlation of x and y given the columns of z (least squares with an intercept)."""
    zc = np.column_stack([np.ones(len(x)), z])
    rx = x - zc @ np.linalg.lstsq(zc, x, rcond=None)[0]
    ry = y - zc @ np.linalg.lstsq(zc, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1] ** 2)


def planted_run(data, names, parent, strength, key, tier0_cols):
    """One planted outcome added to the graph: its neighbours, and its realized R2 on the parent given tier 0."""
    rng = np.random.default_rng(key)
    y = plant(parent, strength, rng, n=len(data))
    adj, _ = run_pc(np.column_stack([data, y]), names + [PLANTED])
    nbrs = sorted(next(iter(e - {PLANTED})) for e in adj if PLANTED in e)
    pr2 = None if parent is None else partial_r2(standardize(parent), y, data[:, tier0_cols])
    return nbrs, pr2


def resample_run(data, names, key, frac=SUBSAMPLE):
    """The real graph on one random subsample of the subjects (a share `frac`, drawn without replacement, so each is an
    honest sample and PC's error rates stay nominal; a bootstrap's repeated rows would inflate them): its box-cognition
    adjacencies."""
    rng = np.random.default_rng(key)
    idx = np.sort(rng.choice(len(data), int(round(frac * len(data))), replace=False))
    adj, _ = run_pc(data[idx], names)
    return [list(e) for e in S225.box_cognition(adj)]


def tasks_for_seed(s, boxes, left_out, repeats=None, strengths=STRENGTHS, repeats_mtl=REPEATS_MTL, resamples=RESAMPLES):
    """Every run of one seed: (condition, parent, strength index, repeat). Parent: a box number, "age" or None."""
    rep = dict(REPEATS, **(repeats or {}))
    out = []
    for k in range(len(strengths)):
        for b in boxes:
            out += [("in", b, k, r) for r in range(rep["in"])]
        for b in left_out:
            out += [("out", b, k, r) for r in range(repeats_mtl if b == MTL_BOX else rep["out"])]
        out += [("age", "age", k, r) for r in range(rep["age"])]
    out += [("null", None, None, r) for r in range(rep["null"])]
    out += [("resample", None, None, r) for r in range(resamples)]
    return out


def key_of(s, cond, parent, k, r):
    pid = parent if isinstance(parent, (int, np.integer)) else 0
    return [SEED, int(s), CODE[cond], int(pid), 0 if k is None else int(k) + 1, int(r)]


def run_seed(s, data, names, box_nodes_s, boxes, left_out, jobs, strengths=STRENGTHS, **kw):
    """All runs of one seed, in parallel. box_nodes_s maps a box number to its node on the graph's rows."""
    from joblib import Parallel, delayed

    tier0_cols = [names.index(c) for c in TIER0 if c in names]
    age = data[:, names.index("age")]
    todo = tasks_for_seed(s, boxes, left_out, strengths=strengths, **kw)

    def call(cond, parent, k, r):
        key = key_of(s, cond, parent, k, r)
        if cond == "resample":
            return delayed(resample_run)(data, names, key)
        p = None if cond == "null" else age if cond == "age" else box_nodes_s[parent]
        return delayed(planted_run)(data, names, p, 0.0 if k is None else strengths[k], key, tier0_cols)

    res = Parallel(n_jobs=jobs, backend="loky")(call(*t) for t in todo)
    records, resamples = [], []
    for (cond, parent, k, r), out in zip(todo, res):
        if cond == "resample":
            resamples.append(out)
        else:
            nbrs, pr2 = out
            records.append({"seed": int(s), "cond": cond, "parent": parent if parent is None or parent == "age"
                            else int(parent), "k": k, "r": int(r), "nbrs": nbrs, "pr2": pr2})
    return records, resamples


# --- summaries and rules ----------------------------------------------------------------------------------------------


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def rate(flags):
    flags = [bool(f) for f in flags]
    k, n = sum(flags), len(flags)
    return {"rate": k / n if n else None, "k": k, "n": n, "ci": wilson(k, n)}


def is_box(name):
    return name.startswith("box")


def box_name(b):
    return f"box{int(b):03d}"


def summarise(records, strengths=STRENGTHS):
    """Per condition and strength: the shares of runs that find the planted link and that add false or wrong links."""
    out = {"in": [], "out": [], "out_mtl": [], "age": [], "age_pooled": None, "null": None}
    for k, st in enumerate(strengths):
        recs = [r for r in records if r["cond"] == "in" and r["k"] == k]
        hit = [box_name(r["parent"]) in r["nbrs"] for r in recs]
        wrong = [any(is_box(n) and n != box_name(r["parent"]) for n in r["nbrs"]) for r in recs]
        clin = [any(not is_box(n) for n in r["nbrs"]) for r in recs]
        out["in"].append({"strength": st, "hit": rate(hit), "wrong_box": rate(wrong), "clinical_neighbour": rate(clin),
                          "pr2_mean": float(np.mean([r["pr2"] for r in recs])) if recs else None})
        for key, sel in (("out", lambda r: True), ("out_mtl", lambda r: r["parent"] == MTL_BOX)):
            recs = [r for r in records if r["cond"] == "out" and r["k"] == k and sel(r)]
            linked = [any(is_box(n) for n in r["nbrs"]) for r in recs]
            out[key].append({"strength": st, "linked": rate(linked),
                             "pr2_mean": float(np.mean([r["pr2"] for r in recs])) if recs else None})
        recs = [r for r in records if r["cond"] == "age" and r["k"] == k]
        out["age"].append({"strength": st, "hit": rate(["age" in r["nbrs"] for r in recs]),
                           "false_box": rate([any(is_box(n) for n in r["nbrs"]) for r in recs])})
    recs = [r for r in records if r["cond"] == "age"]
    out["age_pooled"] = {"hit": rate(["age" in r["nbrs"] for r in recs]),
                         "false_box": rate([any(is_box(n) for n in r["nbrs"]) for r in recs])}
    recs = [r for r in records if r["cond"] == "null"]
    out["null"] = {"false_box": rate([any(is_box(n) for n in r["nbrs"]) for r in recs]),
                   "false_any": rate([bool(r["nbrs"]) for r in recs]),
                   "box_pairs_per_run": float(np.mean([sum(is_box(n) for n in r["nbrs"]) for r in recs])) if recs
                   else None}
    return out


def per_box(records, cond, strengths=STRENGTHS):
    """Per planted box (pooled over seeds and repeats), per strength: the hit (in) or linked (out) rate, and the
    boxes the outcome was linked to instead."""
    out = {}
    for r in records:
        if r["cond"] != cond:
            continue
        d = out.setdefault(box_name(r["parent"]), {"runs": [0] * len(strengths), "found": [0] * len(strengths),
                                                   "linked_to": {}})
        d["runs"][r["k"]] += 1
        boxes = [n for n in r["nbrs"] if is_box(n)]
        d["found"][r["k"]] += (box_name(r["parent"]) in boxes) if cond == "in" else bool(boxes)
        for n in boxes:
            if n != box_name(r["parent"]):
                d["linked_to"][n] = d["linked_to"].get(n, 0) + 1
    return out


def first_at(curve, field, strengths=STRENGTHS):
    for row, st in zip(curve, strengths):
        if row[field]["rate"] is not None and row[field]["rate"] >= HIT:
            return st
    return None


def resample_freq(by_seed):
    """Per seed: how often each box-cognition adjacency appears across the subsamples."""
    out = {}
    for s, runs in by_seed.items():
        counts = {}
        for adjs in runs:
            for e in adjs:
                key = "-".join(sorted(e))
                counts[key] = counts.get(key, 0) + 1
        out[str(s)] = {"resamples": len(runs), "freq": {k: v / len(runs) for k, v in sorted(counts.items())},
                       "n_adjacencies_mean": float(np.mean([len(a) for a in runs])) if runs else None}
    return out


def edge_verdict(freqs):
    """R226d for one edge, from its frequency across the subsamples in each seed."""
    if sum(f >= ROBUST for f in freqs) >= 2:
        return "robust"
    if sum(f < FRAGILE for f in freqs) >= 2:
        return "fragile"
    return "moderate"


def verdicts(summary, resample, edges, strengths=STRENGTHS):
    s80 = first_at(summary["in"], "hit", strengths)
    s80_out = first_at(summary["out"], "linked", strengths)
    s80_mtl = first_at(summary["out_mtl"], "linked", strengths)
    a = ("a box link of strength %s or more is found in at least %d%% of runs" % (s80, round(100 * HIT)) if s80
         else "no strength up to %s is found in %d%% of runs" % (strengths[-1], round(100 * HIT)))
    null_ok = summary["null"]["false_box"]["rate"] <= FALSE
    age_ok = summary["age_pooled"]["false_box"]["rate"] <= FALSE
    naming = [row["wrong_box"]["rate"] for row, st in zip(summary["in"], strengths) if s80 is not None and st >= s80]
    naming_ok = None if s80 is None else all(w <= WRONG for w in naming)
    fails = [x for x, ok in (("noise outcomes get box links", null_ok), ("age-only outcomes get box links", age_ok),
                             ("planted box links are named with other boxes", naming_ok)) if ok is False]
    b = "specific" if not fails else "not specific: " + ", ".join(fails)
    if naming_ok is None:
        b += " (naming not ruled: no strength reaches the detection line)"
    if s80_out is None:
        c = "links through boxes left out are not seen"
    elif s80 is not None and s80_out <= 2 * s80:
        c = "the graph's boxes stand in for the boxes left out"
    else:
        c = "links through boxes left out are seen only when stronger"
    d = {}
    for e in edges:
        key = "-".join(sorted(e))
        freqs = [resample[str(s)]["freq"].get(key, 0.0) for s in SEEDS if str(s) in resample]
        d[key] = {"freq": freqs, "verdict": edge_verdict(freqs)}
    return {"R226a": {"s80": s80, "reading": a},
            "R226b": {"null_ok": null_ok, "age_ok": age_ok, "naming_ok": naming_ok, "reading": b},
            "R226c": {"s80_out": s80_out, "s80_mtl": s80_mtl, "reading": c},
            "R226d": d}


# --- the job ------------------------------------------------------------------------------------------------------------


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S
    import score221 as S21

    t0 = time.time()
    ref = json.loads(Path(a.stage225).read_text())
    report = {"stage": 226, "part": "adni", "alpha": S225.ALPHA, "strengths": list(STRENGTHS), "repeats": REPEATS,
              "repeats_mtl": REPEATS_MTL, "resamples": RESAMPLES, "subsample": SUBSAMPLE, "quick": bool(a.quick)}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 226 stops: {reason}")

    # stage 225's nodes, rebuilt with its own calls
    codes, train, held, ids = {}, None, None, None
    for s in SEEDS:
        try:
            t1, fl, train, held, ids_s = S21.load_export(Path(a.codes) / f"s{s}_160k.npz", a.bank)
        except (ValueError, OSError, KeyError) as e:
            stop(str(e))
        ids = ids_s if ids is None else ids
        codes[s] = (t1, fl)
    k = codes[SEEDS[0]][0].shape[1]
    tasks = [(s, b) for s in SEEDS for b in range(k)]
    res = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(S225.first_direction)(codes[s][0][train, b], codes[s][1][train, b], codes[s][0][held, b],
                                      codes[s][1][held, b]) for s, b in tasks)
    del codes
    nodes = {s: {} for s in SEEDS}
    for (s, b), (v, _) in zip(tasks, res):
        if v is not None:
            nodes[s][b] = v
    stab = S225.seed_stability(nodes, held)
    boxes = sorted(sorted(stab, key=lambda b: -stab[b])[:S225.N_BOXES])
    nodes = S225.align(nodes, boxes, held)
    ref_boxes = sorted(int(b) for b in ref["selection"]["stability"])
    report["gate"] = {"boxes_equal": boxes == ref_boxes}
    if boxes != ref_boxes:
        stop(f"G1: the 32 boxes differ from stage 225's ({boxes} against {ref_boxes})")
    print(f"G1: the same 32 boxes as stage 225 ({time.time() - t0:.0f} s)", flush=True)

    z, _, _, inputs = R.load_work(Path(a.work))
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    pos = {sid: i for i, sid in enumerate(ids)}
    rows = np.array([pos[sid] for sid in subjects])
    base = np.asarray(inputs["base"], np.float64)
    labels = np.asarray(inputs["labels"], np.float64)
    clin, ok, _, _ = S225.clinical_table(labels, list(R.STEP_C_LABELS), base, min_cases=a.min_cases)
    if list(clin) != ref["clinical"]["kept"] or int(ok.sum()) != ref["clinical"]["subjects"]:
        stop(f"G1: the clinical variables or subjects differ from stage 225's ({list(clin)} on {int(ok.sum())})")
    missing = [c for c in TIER0 if c not in clin]
    if missing:
        stop(f"tier 0 incomplete: {missing}")
    box_names = [box_name(b) for b in boxes]
    names = box_names + list(clin)
    data = {s: np.column_stack([nodes[s][b][rows] for b in boxes] + [clin[c] for c in clin])[ok] for s in SEEDS}
    same = {}
    for s in SEEDS:
        _, edges = run_pc(data[s], names)
        same[str(s)] = edges == ref["graphs"][str(s)]["edges"]
    report["gate"]["graphs_equal"] = same
    if not all(same.values()):
        stop(f"G1: the rebuilt graphs differ from stage 225's ({same})")
    report["subjects"] = int(ok.sum())
    print(f"G1: stage 225's graphs rebuilt exactly on {int(ok.sum())} subjects ({time.time() - t0:.0f} s)", flush=True)

    # the boxes left out: box 214 and a seeded sample of the others with a node in every seed
    others = sorted(b for b in nodes[SEEDS[0]] if b not in boxes and b != MTL_BOX and all(b in nodes[s] for s in SEEDS))
    if not all(MTL_BOX in nodes[s] for s in SEEDS) or MTL_BOX in boxes:
        stop(f"box {MTL_BOX} has no node in every seed, or is in the graph")
    left_out = [MTL_BOX] + sorted(np.random.default_rng(SEED).choice(others, min(LEFT_OUT, len(others)),
                                                                     replace=False).tolist())
    report["left_out"] = left_out

    # described: the real box-score pairs' R2 given tier 0, and the left-out boxes' best stand-in in the graph
    t0c = [names.index(c) for c in TIER0]
    scores = [c for c in clin if c in S225.TIER2]
    real = {}
    for s in SEEDS:
        real[str(s)] = {f"{bn}-{c}": partial_r2(data[s][:, i], data[s][:, names.index(c)], data[s][:, t0c])
                        for i, bn in enumerate(box_names) for c in scores}
    report["real_pr2"] = real
    stand_in = {}
    for s in SEEDS:
        stand_in[str(s)] = {}
        for b in left_out:
            v = nodes[s][b][rows][ok]
            rs = [abs(np.corrcoef(v, data[s][:, i])[0, 1]) for i in range(len(boxes))]
            stand_in[str(s)][box_name(b)] = {"best": box_names[int(np.argmax(rs))], "r": float(max(rs))}
    report["left_out_stand_in"] = stand_in
    save()

    # the planted runs and the subsamples
    records, resampled = [], {}
    for s in SEEDS:
        box_nodes = {b: nodes[s][b][rows][ok] for b in boxes + left_out}
        rec, rs = run_seed(s, data[s], names, box_nodes, boxes, left_out, a.jobs, **QUICK if a.quick else {})
        records += rec
        resampled[s] = rs
        print(f"s{s}: {len(rec)} planted runs and {len(rs)} subsamples ({time.time() - t0:.0f} s)", flush=True)
    report["summary"] = summarise(records)
    report["per_box_in"] = per_box(records, "in")
    report["per_box_out"] = per_box(records, "out")
    report["resample"] = resample_freq(resampled)
    ref_edges = sorted({tuple(e) for s in SEEDS for e in ref["graphs"][str(s)]["box_cognition"]})
    report["verdicts"] = verdicts(report["summary"], report["resample"], ref_edges)
    report["runs"] = [[r["seed"], r["cond"], r["parent"], r["k"], r["r"], r["nbrs"]] for r in records]
    report["seconds"] = round(time.time() - t0)
    save()
    print("R226: " + "; ".join(f"{k} {v.get('reading', v)}" for k, v in report["verdicts"].items()), flush=True)


# --- the rules ----------------------------------------------------------------------------------------------------------


def fmt_rate(x):
    r = x["rate"]
    return "-" if r is None else f"{r:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}] ({x['k']}/{x['n']})"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 226: stopped: {rep['stopped']}\n"
    else:
        sm, v = rep["summary"], rep["verdicts"]
        lines = [f"== Stage 226, ADNI: planted links on stage 225's graph ({rep['subjects']} subjects, alpha "
                 f"{rep['alpha']}); gate G1: boxes equal {rep['gate']['boxes_equal']}, graphs equal "
                 f"{rep['gate']['graphs_equal']}",
                 "-- in the graph (outcome caused by one of the 32 box nodes): strength | found | other box linked | "
                 "clinical neighbour | R2 given tier 0"]
        for row in sm["in"]:
            lines.append(f"   {row['strength']:.3f} | {fmt_rate(row['hit'])} | {fmt_rate(row['wrong_box'])} | "
                         f"{fmt_rate(row['clinical_neighbour'])} | {row['pr2_mean']:.4f}")
        lines.append("-- left out (outcome caused by a box outside the graph): strength | linked to any box | box 214 "
                     "alone")
        for row, mtl in zip(sm["out"], sm["out_mtl"]):
            lines.append(f"   {row['strength']:.3f} | {fmt_rate(row['linked'])} | {fmt_rate(mtl['linked'])}")
        lines.append("-- age only: strength | age found | linked to a box")
        for row in sm["age"]:
            lines.append(f"   {row['strength']:.3f} | {fmt_rate(row['hit'])} | {fmt_rate(row['false_box'])}")
        lines.append(f"   pooled | {fmt_rate(sm['age_pooled']['hit'])} | {fmt_rate(sm['age_pooled']['false_box'])}")
        lines.append(f"-- noise only: linked to a box {fmt_rate(sm['null']['false_box'])}; to anything "
                     f"{fmt_rate(sm['null']['false_any'])}")
        for s, b in rep["resample"].items():
            top = sorted(b["freq"].items(), key=lambda kv: -kv[1])[:6]
            lines.append(f"-- subsamples s{s} ({b['resamples']} of {rep['subsample']:.0%}; mean "
                         f"{b['n_adjacencies_mean']:.2f} box-cognition adjacencies): "
                         + "; ".join(f"{k} {f:.2f}" for k, f in top))
        r224 = {k: [rep["real_pr2"][s][k] for s in rep["real_pr2"]] for k in ("box224-adas13", "box224-faq")
                if k in rep["real_pr2"][next(iter(rep["real_pr2"]))]}
        lines.append("-- real R2 given tier 0 (per seed): " + "; ".join(
            f"{k} " + "/".join(f"{x:.3f}" for x in xs) for k, xs in r224.items()))
        pairs = list(rep["real_pr2"][next(iter(rep["real_pr2"]))])
        mean = {k: float(np.mean([rep["real_pr2"][s][k] for s in rep["real_pr2"]])) for k in pairs}
        top = sorted(mean, key=lambda k: -mean[k])[:8]
        s80 = v["R226a"]["s80"]
        lines.append("-- real R2 given tier 0, largest pairs (mean over seeds): "
                     + "; ".join(f"{k} {mean[k]:.3f}" for k in top)
                     + (f"; pairs at or above s80 ({s80}): {sum(x >= s80 for x in mean.values())} of {len(mean)}"
                        if s80 else ""))
        lines.append(f"rule R226a: {v['R226a']['reading']}")
        lines.append(f"rule R226b: {v['R226b']['reading']}")
        lines.append(f"rule R226c: {v['R226c']['reading']} (any left-out box: {v['R226c']['s80_out']}; box 214: "
                     f"{v['R226c']['s80_mtl']})")
        for e, d in v["R226d"].items():
            lines.append(f"rule R226d: {e} found in " + "/".join(f"{f:.2f}" for f in d["freq"]) +
                         f" of subsamples -> {d['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.out, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for k in ("codes", "work", "bank", "stage225"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=30)
    p.add_argument("--min-cases", type=int, default=S225.MIN_CASES)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    p.add_argument("--quick", action="store_true", help="PC stand-in test only: a few runs per condition")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
