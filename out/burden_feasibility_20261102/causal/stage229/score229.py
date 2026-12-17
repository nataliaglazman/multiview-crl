"""Stage 229 (rules in causal/stage229/NOTES.md, written 16 Dec 2026 10:40 after two noise checks on simulated data and
before any ADNI result): two follow-ups to stage 226 on stage 225's graphs.

Part A: stage 225's 70% graph (730 subjects) with box 214 (left hippocampus-amygdala, not among the 32) added as a 33rd
box node. On 100 random 80% subsamples per seed, each run with and without box 214: how often box 224 and box 214 are
adjacent to a cognitive score (R229a). Planted outcomes caused by either box: can PC tell them apart (R229b)?

Part B: stage 225 amendment A1's 40% graph (303 subjects, six biomarkers). On 100 random 80% subsamples per seed: how
often each A1 biomarker edge and each A1 arrow inside tier 1 comes back (R229c). Planted outcomes caused by a biomarker:
how strong must its link be to be found (R229d)? Described: the separating sets behind the arrows, the marginal
correlations among APOE4, age and the biomarkers, and the real biomarker-score and biomarker-box R2 given tier 0.

Gates: G1 (stage 225's 32 boxes, subjects and graphs rebuilt exactly), G2 (box 214's node has stage 226's |r| with box
224), G3 (A1's clinical variables, subjects and graphs rebuilt exactly).

Reused unchanged: score226 (run_pc with a planted node in tier 2, plant, partial_r2, planted_run, wilson, rate,
edge_verdict), score225 (first_direction, seed_stability, align, clinical_table, box_cognition, tiers), score225_a1
(clinical_table with the 40% panel rule), score221 (load_export), region_adni, score179 (subjects_156).

    python score229.py OUT.json --codes DIR --work WORK --bank BANK --stage225 S225.json --stage225-a1 A1.json
        --stage226 S226.json [--exports156 ... --freesurfer ...] [--jobs 30] [--min-cases 500]
    python score229.py rules OUT.json [--summary TXT]

Everything in OUT.json is an aggregate (rates, counts, node names, correlations, separating sets); no per-subject value
leaves the job.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import score225 as S225
import score225_a1 as A1
import score226 as S226

SEEDS = S225.SEEDS
MTL_BOX = 214  # the box added; it is compared with stage 226's best stand-in for it (box 224 on ADNI, every seed)
A_STRENGTHS = (0.08, 0.16)
A_REPEATS, A_NULL = 64, 64  # per seed: planted outcomes per cause and strength; noise outcomes
B_STRENGTHS = (0.02, 0.04, 0.08, 0.16, 0.32)
B_REPEATS, B_NULL = 16, 64  # per seed: planted outcomes per biomarker and strength; noise outcomes
RESAMPLES = 100
SUBSAMPLE = 0.8  # share of the subjects in each subsample, drawn without replacement
SEED = 229
MARGIN = 0.30  # R229a
HIT, OTHER = 0.80, 0.10  # R229b (and HIT for R229d)
TIER0 = S226.TIER0
BIO = ("ptau217", "ab42_40", "nfl", "gfap", "tau_meta_temporal", "tau_entorhinal")  # A1 kept these six on ADNI
CODE = {"a_plant": 1, "a_null": 2, "a_sub": 3, "b_plant": 4, "b_null": 5, "b_sub": 6}
QUICK = {"a_repeats": 2, "a_null": 2, "b_repeats": 1, "b_null": 2, "resamples": 3}  # the PC stand-in test only
EPS = 1e-9


def key_of(s, cond, a=0, b=0, c=0):
    return [SEED, int(s), CODE[cond], int(a), int(b), int(c)]


def draw(n, key, frac=SUBSAMPLE):
    rng = np.random.default_rng(key)
    return np.sort(rng.choice(n, int(round(frac * n)), replace=False))


def run_pc_cg(data, names, alpha=S225.ALPHA):
    """score226.run_pc, returning causal-learn's graph object too (for its separating sets); the test checks the
    adjacencies and marks equal to score226's."""
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    nodes = [GraphNode(f"X{i + 1}") for i in range(len(names))]
    bk = BackgroundKnowledge()
    for node, name in zip(nodes, names):
        bk.add_node_to_tier(node, S226.tier_of(name))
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
    return adj, edges, cg


def arrows_of(edges, keep=lambda a, b: True):
    """{"a b" (sorted pair): "a -> b" or "a -- b"} for the edges with keep(a, b)."""
    out = {}
    for a, m, b in edges:
        if not keep(a, b):
            continue
        if m == "<-":
            a, m, b = b, "->", a
        pair = " ".join(sorted((a, b)))
        out[pair] = f"{a} -> {b}" if m == "->" else " -- ".join(sorted((a, b)))
    return out


def bio_of(clin):
    """The biomarkers: the kept clinical variables in tier 1 (A1's own definition of a biomarker edge)."""
    return [c for c in clin if c in S225.TIER1]


def with_bio(bio):
    bio = set(bio)
    return lambda a, b: a in bio or b in bio


def fisher_p(r, n):
    z = abs(math.atanh(max(min(r, 0.999999), -0.999999))) * math.sqrt(n - 3)
    return math.erfc(z / math.sqrt(2))


# --- part A: box 214 in the graph -------------------------------------------------------------------------------------


def a_subsample(data32, names32, data33, names33, key):
    """One subsample, the same draw with and without box 214: each graph's box-cognition adjacencies."""
    idx = draw(len(data32), key)
    adj32, _ = S226.run_pc(data32[idx], names32)
    adj33, _ = S226.run_pc(data33[idx], names33)
    return {"without": [list(e) for e in S225.box_cognition(adj32)],
            "with": [list(e) for e in S225.box_cognition(adj33)]}


def a_runs(s, data32, names32, data33, names33, keep, jobs, a_repeats=A_REPEATS, a_null=A_NULL, resamples=RESAMPLES):
    from joblib import Parallel, delayed

    t0 = [names33.index(c) for c in TIER0]
    todo = [("a_plant", cause, k, r) for cause in (MTL_BOX, keep) for k in range(len(A_STRENGTHS))
            for r in range(a_repeats)]
    todo += [("a_null", None, None, r) for r in range(a_null)]
    todo += [("a_sub", None, None, r) for r in range(resamples)]

    def call(cond, cause, k, r):
        key = key_of(s, cond, cause or 0, 0 if k is None else k + 1, r)
        if cond == "a_sub":
            return delayed(a_subsample)(data32, names32, data33, names33, key)
        p = None if cause is None else data33[:, names33.index(S226.box_name(cause))]
        return delayed(S226.planted_run)(data33, names33, p, 0.0 if k is None else A_STRENGTHS[k], key, t0)

    res = Parallel(n_jobs=jobs, backend="loky")(call(*t) for t in todo)
    records, subs = [], []
    for (cond, cause, k, r), out in zip(todo, res):
        if cond == "a_sub":
            subs.append(out)
        else:
            records.append({"seed": int(s), "cond": cond, "parent": cause, "k": k, "r": int(r), "nbrs": out[0],
                            "pr2": out[1]})
    return records, subs


def a_summary(records, subs_by_seed, keep):
    kn, mn = S226.box_name(keep), S226.box_name(MTL_BOX)
    planted = {}
    for cause, other in ((MTL_BOX, keep), (keep, MTL_BOX)):
        rows = []
        for k, st in enumerate(A_STRENGTHS):
            recs = [r for r in records if r["cond"] == "a_plant" and r["parent"] == cause and r["k"] == k]
            rows.append({"strength": st, "found": S226.rate([S226.box_name(cause) in r["nbrs"] for r in recs]),
                         "other": S226.rate([S226.box_name(other) in r["nbrs"] for r in recs]),
                         "other_any_box": S226.rate([any(S226.is_box(n) and n != S226.box_name(cause)
                                                         for n in r["nbrs"]) for r in recs]),
                         "pr2_mean": float(np.mean([r["pr2"] for r in recs])) if recs else None})
        planted[S226.box_name(cause)] = rows
    nulls = [r for r in records if r["cond"] == "a_null"]
    null = {"either_box": S226.rate([any(n in (mn, kn) for n in r["nbrs"]) for r in nulls]),
            "any_box": S226.rate([any(S226.is_box(n) for n in r["nbrs"]) for r in nulls])}
    subs = {}
    for s, runs in subs_by_seed.items():
        n = len(runs)

        def share(key, box):
            return sum(any(box in e for e in run[key]) for run in runs) / n if n else None

        def edges(key):
            c = {}
            for run in runs:
                for e in run[key]:
                    k2 = "-".join(sorted(e))
                    c[k2] = c.get(k2, 0) + 1
            return {k2: v / n for k2, v in sorted(c.items(), key=lambda kv: -kv[1])}

        fk, fm = share("with", kn), share("with", mn)
        subs[str(s)] = {"resamples": n, "f_keep": fk, "f214": fm, "d": fk - fm,
                        "f_keep_without": share("without", kn), "edges_with": edges("with"),
                        "edges_without": edges("without"),
                        "n_with_mean": float(np.mean([len(run["with"]) for run in runs])) if n else None}
    return planted, null, subs


def verdict_a(subs, keep):
    ds = [subs[str(s)]["d"] for s in SEEDS if str(s) in subs]
    if sum(d >= MARGIN - EPS for d in ds) >= 2:
        return f"the link stays on box {keep}"
    if sum(d <= -MARGIN + EPS for d in ds) >= 2:
        return f"the link moves to box {MTL_BOX}"
    return "neither box carries it alone"


def verdict_b(planted, keep):
    k = A_STRENGTHS.index(0.16)
    kn, mn = S226.box_name(keep), S226.box_name(MTL_BOX)
    fails = []
    for cause, other in ((mn, kn), (kn, mn)):
        row = planted[cause][k]
        if row["found"]["rate"] is None or row["found"]["rate"] < HIT - EPS:
            fails.append(f"an outcome caused by {cause} is adjacent to it in {row['found']['rate']:.2f} of runs "
                         f"(needs {HIT:.2f})")
        if row["other"]["rate"] is None or row["other"]["rate"] > OTHER + EPS:
            fails.append(f"an outcome caused by {cause} is adjacent to {other} in {row['other']['rate']:.2f} of runs "
                         f"(at most {OTHER:.2f})")
    return {"fails": fails, "reading": "separates" if not fails else "does not separate: " + "; ".join(fails)}


# --- part B: the biomarker edges ----------------------------------------------------------------------------------------


def b_subsample(data, names, bio, key):
    """One subsample: every edge with a biomarker end, as {pair: arrow}."""
    idx = draw(len(data), key)
    _, edges = S226.run_pc(data[idx], names)
    return arrows_of(edges, with_bio(bio))


def b_runs(s, data, names, bio, jobs, b_repeats=B_REPEATS, b_null=B_NULL, resamples=RESAMPLES):
    from joblib import Parallel, delayed

    t0 = [names.index(c) for c in TIER0]
    todo = [("b_plant", i, k, r) for i in range(len(bio)) for k in range(len(B_STRENGTHS)) for r in range(b_repeats)]
    todo += [("b_null", None, None, r) for r in range(b_null)]
    todo += [("b_sub", None, None, r) for r in range(resamples)]

    def call(cond, i, k, r):
        key = key_of(s, cond, 0 if i is None else i + 1, 0 if k is None else k + 1, r)
        if cond == "b_sub":
            return delayed(b_subsample)(data, names, bio, key)
        p = None if i is None else data[:, names.index(bio[i])]
        return delayed(S226.planted_run)(data, names, p, 0.0 if k is None else B_STRENGTHS[k], key, t0)

    res = Parallel(n_jobs=jobs, backend="loky")(call(*t) for t in todo)
    records, subs = [], []
    for (cond, i, k, r), out in zip(todo, res):
        if cond == "b_sub":
            subs.append(out)
        else:
            records.append({"seed": int(s), "cond": cond, "parent": None if i is None else bio[i], "k": k,
                            "r": int(r), "nbrs": out[0], "pr2": out[1]})
    return records, subs


def b_summary(records, subs_by_seed, ref_edges, ref_arrows, bio):
    pooled, per = [], {}
    for k, st in enumerate(B_STRENGTHS):
        recs = [r for r in records if r["cond"] == "b_plant" and r["k"] == k]
        pooled.append({"strength": st, "found": S226.rate([r["parent"] in r["nbrs"] for r in recs]),
                       "other_node": S226.rate([any(n != r["parent"] for n in r["nbrs"]) for r in recs]),
                       "pr2_mean": float(np.mean([r["pr2"] for r in recs])) if recs else None})
        for b in bio:
            rb = [r for r in recs if r["parent"] == b]
            per.setdefault(b, []).append({"strength": st, "found": S226.rate([b in r["nbrs"] for r in rb]),
                                          "pr2_mean": float(np.mean([r["pr2"] for r in rb])) if rb else None})
    nulls = [r for r in records if r["cond"] == "b_null"]
    null = {"biomarker": S226.rate([any(n in bio for n in r["nbrs"]) for r in nulls]),
            "box": S226.rate([any(S226.is_box(n) for n in r["nbrs"]) for r in nulls]),
            "any": S226.rate([bool(r["nbrs"]) for r in nulls])}
    subs = {}
    for s, runs in subs_by_seed.items():
        n = len(runs)
        edge = {p: sum(p in run for run in runs) / n for p in ref_edges}
        arrow = {a: sum(run.get(" ".join(sorted(a.split(" -> "))), "") == a for run in runs) / n for a in ref_arrows}
        reverse = {a: sum(run.get(" ".join(sorted(a.split(" -> "))), "") == " -> ".join(a.split(" -> ")[::-1])
                          for run in runs) / n for a in ref_arrows}
        other = {}
        for run in runs:
            for p in run:
                if p not in ref_edges:
                    other[p] = other.get(p, 0) + 1
        cog = sum(any(S225.tier_of(x) == 2 for x in p.split()) for run in runs for p in run) / n
        box = sum(any(S226.is_box(x) for x in p.split()) for run in runs for p in run) / n

        def any_of(test):
            return sum(any(test(p) for p in run) for run in runs) / n

        subs[str(s)] = {"resamples": n, "edges": edge, "arrows": arrow, "reversed": reverse,
                        "other_edges": {p: c / n for p, c in sorted(other.items(), key=lambda kv: -kv[1])},
                        "bio_score_per_subsample": cog, "bio_box_per_subsample": box,
                        "any_bio_score": any_of(lambda p: any(S225.tier_of(x) == 2 for x in p.split())),
                        "any_bio_box": any_of(lambda p: any(S226.is_box(x) for x in p.split()))}
    return pooled, per, null, subs


def verdict_c(subs, ref_edges, ref_arrows):
    out = {"edges": {}, "arrows": {}}
    for kind, keys, field in (("edges", ref_edges, "edges"), ("arrows", ref_arrows, "arrows")):
        for key in keys:
            freqs = [subs[str(s)][field][key] for s in SEEDS if str(s) in subs]
            out[kind][key] = {"freq": freqs, "verdict": S226.edge_verdict(freqs)}
    return out


def verdict_d(pooled):
    s80 = next((row["strength"] for row in pooled if row["found"]["rate"] is not None
                and row["found"]["rate"] >= HIT - EPS), None)
    reading = (f"a lone link from a biomarker to a score of strength {s80} or more is found in at least "
               f"{round(100 * HIT)}% of runs" if s80 is not None else
               f"no strength up to {B_STRENGTHS[-1]} is found in {round(100 * HIT)}% of runs")
    return {"s80_bio": s80, "reading": reading}


def separations(cg, names, adj, focus):
    """Described: for each unlinked pair in focus, the separating set(s) PC stored (stable PC stores, per direction,
    the union of every set that separated the pair at the depth it was removed; a pair inside tier 0 is removed by the
    tiers); for each unshielded triple x - y - z with y in focus, whether y is in any stored set for x and z (no: a
    collider, x -> y <- z)."""
    idx = {n: i for i, n in enumerate(names)}

    def sets(a, b):
        raw = cg.sepset[idx[a], idx[b]]
        return None if raw is None else [sorted(names[j] for j in t) for t in raw]

    pairs = {}
    for i, a in enumerate(focus):
        for b in focus[i + 1:]:
            if a in idx and b in idx and frozenset((a, b)) not in adj:
                pairs[f"{a} {b}"] = {"sets": sets(a, b), "tiers": S225.tier_of(a) == 0 and S225.tier_of(b) == 0}
    nbr = {n: sorted(next(iter(e - {n})) for e in adj if n in e) for n in names}
    triples = []
    for y in focus:
        if y not in idx:
            continue
        for i, x in enumerate(nbr[y]):
            for z in nbr[y][i + 1:]:
                if frozenset((x, z)) in adj:
                    continue
                ss = sets(x, z) or []
                triples.append({"x": x, "y": y, "z": z, "sepset": ss, "collider": all(y not in t for t in ss),
                                "tiers": S225.tier_of(x) == 0 and S225.tier_of(z) == 0})
    return pairs, triples


# --- the job ------------------------------------------------------------------------------------------------------------


def score(out, a):
    import region_adni as R
    import score179 as S
    import score221 as S21

    t0 = time.time()
    ref70 = json.loads(Path(a.stage225).read_text())
    ref40 = json.loads(Path(a.stage225_a1).read_text())
    ref226 = json.loads(Path(a.stage226).read_text())
    quick = QUICK if a.quick else {}
    report = {"stage": 229, "part": "adni", "alpha": S225.ALPHA, "quick": bool(a.quick), "resamples": RESAMPLES,
              "subsample": SUBSAMPLE, "a_strengths": list(A_STRENGTHS), "b_strengths": list(B_STRENGTHS),
              "repeats": {"a": A_REPEATS, "a_null": A_NULL, "b": B_REPEATS, "b_null": B_NULL}, "gate": {}}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 229 stops: {reason}")

    # stage 225's nodes, rebuilt with its own calls (as stage 226)
    codes, train, held, ids = {}, None, None, None
    for s in SEEDS:
        try:
            t1, fl, train, held, ids_s = S21.load_export(Path(a.codes) / f"s{s}_160k.npz", a.bank)
        except (ValueError, OSError, KeyError) as e:
            stop(str(e))
        ids = ids_s if ids is None else ids
        codes[s] = (t1, fl)
    from joblib import Parallel, delayed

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
    ref_boxes = sorted(int(b) for b in ref70["selection"]["stability"])
    report["gate"]["boxes_equal"] = boxes == ref_boxes
    if boxes != ref_boxes:
        stop(f"G1: the 32 boxes differ from stage 225's ({boxes} against {ref_boxes})")
    report["box214_stability"] = {"value": stab.get(MTL_BOX), "rank": 1 + sorted(stab, key=lambda b: -stab[b]).index(
        MTL_BOX) if MTL_BOX in stab else None, "of": len(stab), "cut": float(min(stab[b] for b in boxes))}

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
    labnames = list(R.STEP_C_LABELS)
    box_names = [S226.box_name(b) for b in boxes]

    # part A's gates: G1 (stage 225's graphs) and G2 (box 214's node)
    clin, ok, _, _ = S225.clinical_table(labels, labnames, base, min_cases=a.min_cases)
    if list(clin) != ref70["clinical"]["kept"] or int(ok.sum()) != ref70["clinical"]["subjects"]:
        stop(f"G1: the clinical variables or subjects differ from stage 225's ({list(clin)} on {int(ok.sum())})")
    names32 = box_names + list(clin)
    data32 = {s: np.column_stack([nodes[s][b][rows] for b in boxes] + [clin[c] for c in clin])[ok] for s in SEEDS}
    same, base_edges = {}, {}
    for s in SEEDS:
        _, base_edges[s] = S226.run_pc(data32[s], names32)
        same[str(s)] = base_edges[s] == ref70["graphs"][str(s)]["edges"]
    report["gate"]["graphs_equal"] = same
    if not all(same.values()):
        stop(f"G1: the rebuilt graphs differ from stage 225's ({same})")
    print(f"G1: stage 225's boxes and graphs rebuilt exactly on {int(ok.sum())} subjects ({time.time() - t0:.0f} s)",
          flush=True)
    if not all(MTL_BOX in nodes[s] for s in SEEDS):
        stop(f"G2: box {MTL_BOX} has no node in every seed")
    rebuilt = {}
    for s in SEEDS:  # as stage 226's left_out_stand_in: the best-correlated graph box and its |r|
        v = nodes[s][MTL_BOX][rows][ok]
        rs = [abs(np.corrcoef(v, data32[s][:, i])[0, 1]) for i in range(len(boxes))]
        rebuilt[str(s)] = {"best": box_names[int(np.argmax(rs))], "r": float(max(rs))}
    want = {str(s): ref226["left_out_stand_in"][str(s)]["box214"] for s in SEEDS}
    report["gate"]["box214"] = {"rebuilt": rebuilt, "stage226": want}
    if any(rebuilt[s]["best"] != want[s]["best"] or abs(rebuilt[s]["r"] - want[s]["r"]) > 5e-4 for s in want):
        stop(f"G2: box 214's node differs from stage 226's ({rebuilt} against {want})")
    kn = want[str(SEEDS[0])]["best"]  # box 224 on ADNI, the best stand-in in every seed (stage 226)
    report["gate"]["box214"]["same_best_every_seed"] = len({x["best"] for x in want.values()}) == 1
    keep = int(kn[3:])
    print(f"G2: box 214's node as stage 226's; compared with {kn} ({time.time() - t0:.0f} s)", flush=True)

    # part A: box 214 in the graph
    boxes33 = sorted(boxes + [MTL_BOX])
    names33 = [S226.box_name(b) for b in boxes33] + list(clin)
    data33 = {s: np.column_stack([nodes[s][b][rows] for b in boxes33] + [clin[c] for c in clin])[ok] for s in SEEDS}
    t0c = [names33.index(c) for c in TIER0]
    scores = [c for c in clin if c in S225.TIER2]
    graphs, pr2 = {}, {}
    for s in SEEDS:
        adj, edges = S226.run_pc(data33[s], names33)
        bc = S225.box_cognition(adj)
        old = {" ".join(sorted((x, y))) for x, _, y in base_edges[s]}
        new = {" ".join(sorted((x, y))) for x, _, y in edges}
        graphs[str(s)] = {"keep_cognition": [x for e in bc if kn in e for x in e if x != kn],
                          "box214_cognition": [x for e in bc if "box214" in e for x in e if x != "box214"],
                          "box_cognition": [list(e) for e in bc],
                          "box214_edges": [e for e in edges if "box214" in (e[0], e[2])],
                          "added": sorted(p for p in new - old if "box214" not in p),
                          "removed": sorted(old - new)}
        d = data33[s]
        ck, c214 = d[:, names33.index(kn)], d[:, names33.index("box214")]
        pr2[str(s)] = {c: {"keep": S226.partial_r2(ck, d[:, names33.index(c)], d[:, t0c]),
                           "box214": S226.partial_r2(c214, d[:, names33.index(c)], d[:, t0c]),
                           "keep_given_214": S226.partial_r2(ck, d[:, names33.index(c)],
                                                             np.column_stack([d[:, t0c], c214])),
                           "box214_given_keep": S226.partial_r2(c214, d[:, names33.index(c)],
                                                                np.column_stack([d[:, t0c], ck]))}
                       for c in scores}
    report["a"] = {"subjects": int(ok.sum()), "keep": kn, "graphs": graphs, "pr2": pr2}
    save()
    recs_a, subs_a = [], {}
    for s in SEEDS:
        rec, sub = a_runs(s, data32[s], names32, data33[s], names33, keep, a.jobs,
                          **{k2: quick[k2] for k2 in ("a_repeats", "a_null", "resamples") if k2 in quick})
        recs_a += rec
        subs_a[s] = sub
        print(f"A s{s}: {len(rec)} planted runs and {len(sub)} subsamples ({time.time() - t0:.0f} s)", flush=True)
    planted_a, null_a, sub_sum = a_summary(recs_a, subs_a, keep)
    report["a"].update({"planted": planted_a, "null": null_a, "subsamples": sub_sum,
                        "runs": [[r["seed"], r["cond"], r["parent"], r["k"], r["r"], r["nbrs"]] for r in recs_a]})
    report["verdicts"] = {"R229a": {"d": [sub_sum[str(s)]["d"] for s in SEEDS], "reading": verdict_a(sub_sum, keep)},
                          "R229b": verdict_b(planted_a, keep)}
    save()

    # part B: A1's 40% graph (G3), then the biomarker edges
    clin40, ok40, _, _ = A1.clinical_table(labels, labnames, base, coverage=ref40["coverage"],
                                           min_cases=ref40["min_cases"])
    if list(clin40) != ref40["clinical"]["kept"] or int(ok40.sum()) != ref40["clinical"]["subjects"]:
        stop(f"G3: the clinical variables or subjects differ from A1's ({list(clin40)} on {int(ok40.sum())})")
    names40 = box_names + list(clin40)
    data40 = {s: np.column_stack([nodes[s][b][rows] for b in boxes] + [clin40[c] for c in clin40])[ok40]
              for s in SEEDS}
    same40, cgs = {}, {}
    for s in SEEDS:
        adj, edges, cg = run_pc_cg(data40[s], names40)
        same40[str(s)] = edges == ref40["graphs"][str(s)]["edges"]
        cgs[s] = (adj, edges, cg)
    report["gate"]["a1_graphs_equal"] = same40
    if not all(same40.values()):
        stop(f"G3: the rebuilt graphs differ from A1's ({same40})")
    print(f"G3: A1's graphs rebuilt exactly on {int(ok40.sum())} subjects ({time.time() - t0:.0f} s)", flush=True)
    bio = bio_of(clin40)
    if not bio:
        stop("G3: A1 kept no biomarker")
    has_bio = with_bio(bio)
    ref_edges = sorted(k2 for k2 in ref40["biomarker_edges"])
    first = ref40["graphs"][str(SEEDS[0])]["edges"]
    ref_arrows = sorted(v for v in arrows_of(first, lambda x, y: S225.tier_of(x) == 1 and S225.tier_of(y) == 1
                                             and has_bio(x, y)).values() if "->" in v)
    sep = {}
    for s in SEEDS:
        adj, edges, cg = cgs[s]
        pairs, triples = separations(cg, names40, adj, ("apoe4", "age") + tuple(bio))
        sep[str(s)] = {"arrows": arrows_of(edges, has_bio), "separated_pairs": pairs, "triples": triples}
    d0 = data40[SEEDS[0]]
    focus = [c for c in ("apoe4", "age") + tuple(bio) if c in names40]
    corr = {}
    for i, x in enumerate(focus):
        for y in focus[i + 1:]:
            r = float(np.corrcoef(d0[:, names40.index(x)], d0[:, names40.index(y)])[0, 1])
            corr[f"{x} {y}"] = {"r": r, "p": fisher_p(r, len(d0))}
    scores40 = [c for c in clin40 if c in S225.TIER2]
    t040 = [names40.index(c) for c in TIER0]
    pr2_score = {f"{b}-{c}": S226.partial_r2(d0[:, names40.index(b)], d0[:, names40.index(c)], d0[:, t040])
                 for b in bio for c in scores40}
    pr2_box = {str(s): {f"{b}-{bn}": S226.partial_r2(data40[s][:, names40.index(b)], data40[s][:, names40.index(bn)],
                                                     data40[s][:, t040]) for b in bio for bn in box_names}
               for s in SEEDS}
    report["b"] = {"subjects": int(ok40.sum()), "kept": list(clin40), "biomarkers": bio, "ref_edges": ref_edges,
                   "ref_arrows": ref_arrows,
                   "separations": sep, "corr": corr, "pr2_score": pr2_score, "pr2_box": pr2_box}
    save()
    recs_b, subs_b = [], {}
    for s in SEEDS:
        rec, sub = b_runs(s, data40[s], names40, bio, a.jobs,
                          **{k2: quick[k2] for k2 in ("b_repeats", "b_null", "resamples") if k2 in quick})
        recs_b += rec
        subs_b[s] = sub
        print(f"B s{s}: {len(rec)} planted runs and {len(sub)} subsamples ({time.time() - t0:.0f} s)", flush=True)
    pooled, per, null_b, sub_b = b_summary(recs_b, subs_b, ref_edges, ref_arrows, bio)
    report["b"].update({"planted": pooled, "per_biomarker": per, "null": null_b, "subsamples": sub_b,
                        "runs": [[r["seed"], r["cond"], r["parent"], r["k"], r["r"], r["nbrs"]] for r in recs_b]})
    report["verdicts"]["R229c"] = verdict_c(sub_b, ref_edges, ref_arrows)
    report["verdicts"]["R229d"] = verdict_d(pooled)
    report["seconds"] = round(time.time() - t0)
    save()
    v = report["verdicts"]
    print(f"R229: a {v['R229a']['reading']}; b {v['R229b']['reading']}; c edges "
          + ", ".join(f"{k2} {x['verdict']}" for k2, x in v["R229c"]["edges"].items()) + "; c arrows "
          + ", ".join(f"{k2} {x['verdict']}" for k2, x in v["R229c"]["arrows"].items())
          + f"; d {v['R229d']['reading']}", flush=True)


# --- the rules ----------------------------------------------------------------------------------------------------------


def rules(path, summary=None):
    fr = S226.fmt_rate
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 229: stopped: {rep['stopped']}\n"
    else:
        A, B, v = rep["a"], rep["b"], rep["verdicts"]
        kn = A["keep"]
        st = rep["box214_stability"]
        lines = [f"== Stage 229, ADNI: gates G1 {rep['gate']['boxes_equal'] and all(rep['gate']['graphs_equal'].values())}"
                 f", G2 {[(s, x['best'], round(x['r'], 3)) for s, x in rep['gate']['box214']['rebuilt'].items()]}, "
                 f"G3 {rep['gate']['a1_graphs_equal']}",
                 f"== Part A: stage 225's 70% graph with box 214 added ({A['subjects']} subjects); box 214's seed "
                 f"stability {st['value']:.3f} (rank {st['rank']} of {st['of']}; the 32 need {st['cut']:.3f})"]
        for s, g in A["graphs"].items():
            lines.append(f"-- s{s} full sample: {kn} - {g['keep_cognition'] or 'no score'}; box214 - "
                         f"{g['box214_cognition'] or 'no score'}; box 214's edges {g['box214_edges']}; other "
                         f"edges added {g['added']}, removed {g['removed']}")
        for s, x in A["subsamples"].items():
            top = "; ".join(f"{k} {f:.2f}" for k, f in list(x["edges_with"].items())[:5])
            lines.append(f"-- s{s} subsamples ({x['resamples']}): f_{kn} {x['f_keep']:.2f}, f_box214 {x['f214']:.2f} "
                         f"(d {x['d']:+.2f}); f_{kn} without box 214 {x['f_keep_without']:.2f}; edges: {top}")
        for cause, rows in A["planted"].items():
            for row in rows:
                lines.append(f"-- planted from {cause} at {row['strength']:.2f}: found {fr(row['found'])}; the other "
                             f"box {fr(row['other'])}; R2 given tier 0 {row['pr2_mean']:.3f}")
        lines.append(f"-- noise outcomes: linked to box214 or {kn} {fr(A['null']['either_box'])}; any box "
                     f"{fr(A['null']['any_box'])}")
        for c in ("adas13", "faq", "cdrsb", "mmse"):
            xs = [A["pr2"][s].get(c) for s in A["pr2"]]
            if all(xs):
                lines.append(f"-- {c} R2 given tier 0 (per seed): {kn} " + "/".join(f"{x['keep']:.3f}" for x in xs)
                             + "; box214 " + "/".join(f"{x['box214']:.3f}" for x in xs) + f"; {kn} given box214 "
                             + "/".join(f"{x['keep_given_214']:.3f}" for x in xs) + f"; box214 given {kn} "
                             + "/".join(f"{x['box214_given_keep']:.3f}" for x in xs))
        lines.append(f"rule R229a: {v['R229a']['reading']} (d " + "/".join(f"{d:+.2f}" for d in v["R229a"]["d"]) + ")")
        lines.append(f"rule R229b: {v['R229b']['reading']}")
        lines.append(f"== Part B: A1's 40% graph ({B['subjects']} subjects)")
        for s, x in B["subsamples"].items():
            lines.append(f"-- s{s} subsamples ({x['resamples']}): biomarker-score adjacency in "
                         f"{x['any_bio_score']:.2f}, biomarker-box in {x['any_bio_box']:.2f}; other biomarker edges "
                         + "; ".join(f"{k} {f:.2f}" for k, f in list(x["other_edges"].items())[:5]))
        for a_ in B["ref_arrows"]:
            rv = [B["subsamples"][s]["reversed"][a_] for s in B["subsamples"]]
            lines.append(f"-- arrow {a_}: reversed in " + "/".join(f"{x:.2f}" for x in rv) + " of subsamples")
        s0 = next(iter(B["separations"]))
        for t in B["separations"][s0]["triples"]:
            lines.append(f"-- s{s0} triple {t['x']} - {t['y']} - {t['z']}: separated by {t['sepset']} -> "
                         f"{'collider' if t['collider'] else 'not a collider'}")
        weak = sorted(B["corr"].items(), key=lambda kv: -kv[1]["p"])[:6]
        lines.append("-- weakest marginal correlations: " + "; ".join(f"{k} r {x['r']:+.2f} (p {x['p']:.3f})"
                                                                      for k, x in weak))
        top = sorted(B["pr2_score"].items(), key=lambda kv: -kv[1])[:6]
        lines.append("-- largest biomarker-score R2 given tier 0: " + "; ".join(f"{k} {x:.3f}" for k, x in top))
        topb = sorted(B["pr2_box"][next(iter(B["pr2_box"]))].items(), key=lambda kv: -kv[1])[:4]
        lines.append("-- largest biomarker-box R2 given tier 0 (first seed): " + "; ".join(f"{k} {x:.3f}"
                                                                                         for k, x in topb))
        for row in B["planted"]:
            lines.append(f"-- planted from a biomarker at {row['strength']:.2f}: found {fr(row['found'])}; R2 given "
                         f"tier 0 {row['pr2_mean']:.3f}")
        lines.append(f"-- noise outcomes: linked to a biomarker {fr(B['null']['biomarker'])}; a box "
                     f"{fr(B['null']['box'])}")
        for kind in ("edges", "arrows"):
            for k, x in v["R229c"][kind].items():
                lines.append(f"rule R229c ({kind[:-1]}): {k} in " + "/".join(f"{f:.2f}" for f in x["freq"])
                             + f" of subsamples -> {x['verdict']}")
        lines.append(f"rule R229d: {v['R229d']['reading']}")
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
    for k in ("codes", "work", "bank", "stage225", "stage225-a1", "stage226"):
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
