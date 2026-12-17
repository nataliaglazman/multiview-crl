"""Stage 232 (rules in causal/stage232/NOTES.md, written before any ADNI result): does PC miss the biomarker-cognition
link in stage 225 amendment A1's 40% graph (303 subjects) because the ten cognitive scores screen each other?

Stage 229 found no biomarker-score edge, although tau PET's R2 with ADAS-13 given tier 0 is .35, nearly three times the
.13 at which PC finds a lone planted biomarker link in 95% of runs. The explanation tested: the scores largely measure one
shared factor, so given the other scores little of a biomarker's link to any one score remains, and PC removes each
biomarker-score edge by conditioning on other scores.

R232a (the mechanism, full sample): each strong biomarker-score pair (R2 given tier 0 at least .13) tested with PC's own
test (Fisher z, alpha .01) given tier 0 and the other nine scores. R232b (the consequence, 80% subsamples): the ten
scores replaced by one node, their first principal component; is a biomarker adjacent to it? Described: the same tests
given tier 0 and the other tier-1 nodes, PC's stored separating sets for every biomarker-score pair, each score alone
(the other nine removed), the scores' shared share, and each seed's correlation matrix of the graph's nodes (an
aggregate: PC with Fisher z depends on the data only through it and n, so later checks can be run exactly on the PC).

Gate G1: A1's clinical variables, subjects and graphs rebuilt edge for edge (stage 229's G3).

Reused unchanged: score226 (run_pc, partial_r2, tier_of, rate, TIER0), score225 (first_direction, seed_stability,
align, tiers), score225_a1 (clinical_table with the 40% panel rule), score221 (load_export), region_adni, score179
(subjects_156). Copied from score229, which is not imported: draw, the node rebuild (build_nodes) and run_pc_t (its
run_pc_cg with the composite in tier 2).

    python score232.py OUT.json --codes DIR --work WORK --bank BANK --stage225-a1 A1.json --stage229 S229.json
        [--exports156 ... --freesurfer ...] [--jobs 30]
    python score232.py rules OUT.json [--summary TXT]

Everything in OUT.json is an aggregate (rates, counts, node names, p-values, correlations); no per-subject value leaves
the job.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import score225 as S225
import score226 as S226

SEEDS = S225.SEEDS
ALPHA = S225.ALPHA
COG = "cognition"  # the ten scores' first principal component, in tier 2
STRONG = 0.13  # R232a: a strong pair's R2 given tier 0 (stage 229: a lone planted link at this R2 is found in 95% of runs)
SCREEN, NOSCREEN = 0.80, 0.20  # R232a: share of strong pairs independent given tier 0 and the other nine scores
ROBUST, FRAGILE = 0.70, 0.50  # R232b, as R226d and R229c
RESAMPLES = 100
SUBSAMPLE = 0.8
SEED = 232
CODE = {"full": 1, "cog": 2, "alone": 3}
TIER0 = S226.TIER0
EPS = 1e-9


def tier_of(name):
    return 2 if name == COG else S226.tier_of(name)


def run_pc_t(data, names, alpha=ALPHA):
    """score226.run_pc with the composite node in tier 2 (the test checks it equal to run_pc on graphs without it),
    returning causal-learn's graph object too, for its stored separating sets."""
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
    return adj, edges, cg


def draw(n, key, frac=SUBSAMPLE):
    rng = np.random.default_rng(key)
    return np.sort(rng.choice(n, int(round(frac * n)), replace=False))


def fisher_test(corr, i, j, cond, n):
    """PC's test (causal-learn's fisherz) from the correlation matrix: the partial correlation of i and j given cond,
    its Fisher z with n - |cond| - 3 degrees of freedom, and the two-sided p-value."""
    idx = [i, j] + list(cond)
    prec = np.linalg.inv(corr[np.ix_(idx, idx)])
    r = float(-prec[0, 1] / math.sqrt(prec[0, 0] * prec[1, 1]))
    r = max(min(r, 1 - 1e-12), -1 + 1e-12)
    z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(n - len(cond) - 3)
    return r, math.erfc(abs(z) / math.sqrt(2))


def composite(scores, ref="adas13", names=None):
    """The first principal component of the z-scored scores (columns), signed so its loading on `ref` is positive:
    the standardized component, the loadings and its share of the scores' variance."""
    z = (scores - scores.mean(0)) / scores.std(0)
    corr = np.corrcoef(z.T)
    vals, vecs = np.linalg.eigh(corr)
    w = vecs[:, -1]
    k = names.index(ref) if names and ref in names else 0
    if w[k] < 0:
        w = -w
    c = z @ w
    return (c - c.mean()) / c.std(), w, float(vals[-1] / vals.sum())


def strong_pairs(data, names, bio, scores, cut=STRONG):
    """Biomarker-score pairs with R2 given tier 0 at least `cut`, strongest first: [(biomarker, score, R2)]."""
    t0 = [names.index(c) for c in TIER0]
    out = []
    for b in bio:
        for s in scores:
            r2 = S226.partial_r2(data[:, names.index(b)], data[:, names.index(s)], data[:, t0])
            if r2 >= cut - EPS:
                out.append((b, s, r2))
    return sorted(out, key=lambda x: -x[2])


def screen_tests(corr, names, n, pairs, bio, scores):
    """For each pair: PC's test given tier 0 only, given tier 0 and the other nine scores (R232a), given tier 0 and the
    other tier-1 nodes (the other biomarkers and the boxes), and given every other node."""
    ix = {c: i for i, c in enumerate(names)}
    t0 = [ix[c] for c in TIER0]
    tier1 = [ix[c] for c in names if tier_of(c) == 1]
    out = []
    for b, s, r2 in pairs:
        i, j = ix[b], ix[s]
        sets = {"tier0": t0, "other_scores": t0 + [ix[c] for c in scores if c != s],
                "other_tier1": t0 + [k for k in tier1 if k != i],
                "all_others": [k for k in range(len(names)) if k not in (i, j)]}
        row = {"biomarker": b, "score": s, "r2_tier0": r2}
        for key, cond in sets.items():
            r, p = fisher_test(corr, i, j, cond, n)
            row[key] = {"r": r, "p": p, "independent": p > ALPHA, "size": len(cond)}
        out.append(row)
    return out


def verdict_a(tests):
    if not tests:
        return {"share": None, "n": 0, "reading": "not ruled: no strong pair"}
    share = float(np.mean([t["other_scores"]["independent"] for t in tests]))
    reading = ("the other scores screen the links" if share >= SCREEN - EPS else
               "the other scores do not screen them" if share <= NOSCREEN + EPS else "partly")
    return {"share": share, "n": len(tests), "reading": reading}


def verdict_b(freqs):
    if sum(f >= ROBUST - EPS for f in freqs) >= 2:
        return "the link appears"
    if sum(f < FRAGILE - EPS for f in freqs) >= 2:
        return "it does not appear"
    return "moderate"


def bio_adjacent(adj, bio, target):
    """The biomarkers adjacent to `target` (a node name, or a set of names)."""
    targets = {target} if isinstance(target, str) else set(target)
    return sorted({b for e in adj for b in e if b in bio and (e - {b}) & targets})


def sepset_kinds(cg, names, bio, scores):
    """For every unlinked biomarker-score pair: the separating sets PC stored (stable PC stores, per endpoint that
    visited the pair at the depth it was removed, the union of every set that separated it there; an empty entry means
    that endpoint found none) and whether any holds another score, another biomarker, a box, or tier 0 alone."""
    ix = {c: i for i, c in enumerate(names)}
    out = {}
    for b in bio:
        for s in scores:
            raw = cg.sepset[ix[b], ix[s]]
            if cg.G.graph[ix[b], ix[s]] != 0 or raw is None:
                continue
            sets = [sorted(names[k] for k in t) for t in raw]
            flat = {x for t in sets for x in t}
            out[f"{b} {s}"] = {"sets": sets, "other_score": bool(flat & (set(scores) - {s})),
                               "other_biomarker": bool(flat & (set(bio) - {b})),
                               "box": any(S226.is_box(x) for x in flat), "tier0_only": flat <= set(TIER0)}
    return out


def r2_beyond(y, x, z):
    """The share of what z (with an intercept) leaves of y that x explains: 1 - SSE(y ~ z + x) / SSE(y ~ z)."""
    zc = np.column_stack([np.ones(len(y)), z])
    full = np.column_stack([zc, x])
    e0 = y - zc @ np.linalg.lstsq(zc, y, rcond=None)[0]
    e1 = y - full @ np.linalg.lstsq(full, y, rcond=None)[0]
    return float(1.0 - (e1 @ e1) / (e0 @ e0))


def variant_run(data, names, bio, targets, idx):
    """One graph on the given rows (all if idx is None): the biomarkers and boxes adjacent to the target node(s)."""
    adj, edges, _ = run_pc_t(data if idx is None else data[idx], names)
    boxes = sorted({x for e in adj for x in e if S226.is_box(x) and (e - {x}) & targets})
    keep = [e for e in edges if e[0] in targets or e[2] in targets or e[0] in bio or e[2] in bio]
    return bio_adjacent(adj, bio, targets), boxes, keep if idx is None else None


# --- the job ------------------------------------------------------------------------------------------------------------


def build_nodes(a):
    """Stage 225's box nodes on stage 156's subjects and the clinical inputs, with score229's calls unchanged."""
    import region_adni as R
    import score179 as SX
    import score221 as S21
    from joblib import Parallel, delayed

    codes, train, held, ids = {}, None, None, None
    for s in SEEDS:
        t1, fl, train, held, ids_s = S21.load_export(Path(a.codes) / f"s{s}_160k.npz", a.bank)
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
    z, _, _, inputs = R.load_work(Path(a.work))
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects, z_re = np.array(list(R.bank_index(a.bank))), z
    else:
        subjects, z_re, _ = SX.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        raise ValueError(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    pos = {sid: i for i, sid in enumerate(ids)}
    rows = np.array([pos[sid] for sid in subjects])
    return (nodes, boxes, rows, np.asarray(inputs["base"], np.float64), np.asarray(inputs["labels"], np.float64),
            list(R.STEP_C_LABELS))


def score(out, a):
    import score225_a1 as A1
    from joblib import Parallel, delayed

    t0 = time.time()
    ref40 = json.loads(Path(a.stage225_a1).read_text())
    ref229 = json.loads(Path(a.stage229).read_text()) if a.stage229 else None
    resamples = 3 if a.quick else RESAMPLES
    report = {"stage": 232, "part": "adni", "alpha": ALPHA, "quick": bool(a.quick), "resamples": resamples,
              "subsample": SUBSAMPLE, "strong": STRONG, "gate": {}}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 232 stops: {reason}")

    try:
        nodes, boxes, rows, base, labels, labnames = build_nodes(a)
    except (ValueError, OSError, KeyError) as e:
        stop(str(e))
    ref_boxes = sorted(int(b) for b in ref40["selection"]["stability"])
    report["gate"]["boxes_equal"] = boxes == ref_boxes
    if boxes != ref_boxes:
        stop(f"G1: the 32 boxes differ from A1's ({boxes} against {ref_boxes})")
    clin, ok, _, _ = A1.clinical_table(labels, labnames, base, coverage=ref40["coverage"], min_cases=ref40["min_cases"])
    if list(clin) != ref40["clinical"]["kept"] or int(ok.sum()) != ref40["clinical"]["subjects"]:
        stop(f"G1: the clinical variables or subjects differ from A1's ({list(clin)} on {int(ok.sum())})")
    names = [S226.box_name(b) for b in boxes] + list(clin)
    data = {s: np.column_stack([nodes[s][b][rows] for b in boxes] + [clin[c] for c in clin])[ok] for s in SEEDS}
    del nodes
    same, cgs = {}, {}
    for s in SEEDS:
        cgs[s] = run_pc_t(data[s], names)
        same[str(s)] = cgs[s][1] == ref40["graphs"][str(s)]["edges"]
    report["gate"]["graphs_equal"] = same
    if not all(same.values()):
        stop(f"G1: the rebuilt graphs differ from A1's ({same})")
    bio = [c for c in clin if c in S225.TIER1]
    scores = [c for c in clin if c in S225.TIER2]
    if not bio or not scores:
        stop("G1: A1 kept no biomarker or no score")
    d0 = data[SEEDS[0]]
    n = len(d0)
    t0c = [names.index(c) for c in TIER0]
    pr2 = {f"{b}-{c}": S226.partial_r2(d0[:, names.index(b)], d0[:, names.index(c)], d0[:, t0c])
           for b in bio for c in scores}
    if ref229 is not None:
        want = ref229["b"]["pr2_score"]
        diff = max(abs(pr2[k] - want[k]) for k in want) if set(want) == set(pr2) else None
        report["gate"]["pr2_equal_229"] = diff is not None and diff < 1e-9
        if not report["gate"]["pr2_equal_229"]:
            stop(f"G1: the biomarker-score R2 given tier 0 differ from stage 229's (largest difference {diff})")
    print(f"G1: A1's boxes, subjects ({n}) and graphs rebuilt exactly ({time.time() - t0:.0f} s)", flush=True)

    # R232a and the described tests (full sample)
    corr = {s: np.corrcoef(data[s].T) for s in SEEDS}
    pairs = strong_pairs(d0, names, bio, scores)
    tests = {str(s): screen_tests(corr[s], names, n, pairs, bio, scores) for s in SEEDS}
    seps = {str(s): sepset_kinds(cgs[s][2], names, bio, scores) for s in SEEDS}
    comp, w, share = composite(d0[:, [names.index(c) for c in scores]], names=scores)
    structure = {"pc1_share": share, "loadings": {c: float(x) for c, x in zip(scores, w)},
                 "r2_on_other_scores": {c: r2_beyond(d0[:, names.index(c)],
                                                     d0[:, [names.index(x) for x in scores if x != c]], d0[:, t0c])
                                        for c in scores},
                 "composite_r2_tier0": {b: S226.partial_r2(d0[:, names.index(b)], comp, d0[:, t0c]) for b in bio}}
    report.update({"subjects": n, "biomarkers": bio, "scores": scores, "pr2_tier0": pr2,
                   "strong_pairs": [[b, c, r2] for b, c, r2 in pairs], "tests": tests, "sepsets": seps,
                   "structure": structure,
                   "corr": {"names": names, "by_seed": {str(s): corr[s].tolist() for s in SEEDS}}})
    report["verdicts"] = {"R232a": verdict_a(tests[str(SEEDS[0])])}
    save()

    # R232b and each score alone (the same 80% subsamples for every variant)
    keep = [k for k, c in enumerate(names) if tier_of(c) != 2]
    base_names = [names[k] for k in keep]
    vlist = ["full", COG] + scores

    def variant(s, v):
        if v == "full":
            return data[s], names, set(scores)
        col = comp if v == COG else data[s][:, names.index(v)]
        return np.column_stack([data[s][:, keep], col]), base_names + [v], {v}

    def call(s, v, r):
        d, nm, tg = variant(s, v)
        return delayed(variant_run)(d, nm, bio, tg, None if r is None else draw(n, [SEED, int(s), 0, r]))

    runs = {}
    for s in SEEDS:
        todo = [(v, r) for v in vlist for r in [None] + list(range(resamples))]
        res = Parallel(n_jobs=a.jobs, backend="loky")(call(s, v, r) for v, r in todo)
        per = {}
        for v in vlist:
            got = [x for (vv, r), x in zip(todo, res) if vv == v]
            full, subs = got[0], got[1:]
            box_counts = {}
            for _, bx, _ in subs:
                for x in bx:
                    box_counts[x] = box_counts.get(x, 0) + 1
            per[v] = {"full_biomarkers": full[0], "full_boxes": full[1], "full_edges": full[2],
                      "share": float(np.mean([bool(b) for b, _, _ in subs])),
                      "per_biomarker": {b: float(np.mean([b in x for x, _, _ in subs])) for b in bio},
                      "boxes": {x: c / len(subs) for x, c in sorted(box_counts.items(), key=lambda kv: -kv[1])}}
        runs[str(s)] = per
        print(f"s{s}: {len(todo)} graphs ({time.time() - t0:.0f} s)", flush=True)
    report["variants"] = runs
    report["verdicts"]["R232b"] = {"freq": [runs[str(s)][COG]["share"] for s in SEEDS],
                                   "reading": verdict_b([runs[str(s)][COG]["share"] for s in SEEDS])}
    report["seconds"] = round(time.time() - t0)
    save()
    v = report["verdicts"]
    print(f"R232: a {v['R232a']['reading']} (share {v['R232a']['share']}, {v['R232a']['n']} strong pairs); b "
          f"{v['R232b']['reading']} ({v['R232b']['freq']})", flush=True)


# --- the rules ----------------------------------------------------------------------------------------------------------


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 232: stopped: {rep['stopped']}\n"
    else:
        g, st, v = rep["gate"], rep["structure"], rep["verdicts"]
        s0 = str(SEEDS[0])
        lines = [f"== Stage 232, ADNI: gate G1 {g['boxes_equal'] and all(g['graphs_equal'].values())}"
                 f" (graphs {g['graphs_equal']}; R2 equal stage 229's {g.get('pr2_equal_229')}); {rep['subjects']} "
                 f"subjects; {rep['resamples']} subsamples of {rep['subsample']:.0%} per seed",
                 f"-- the ten scores: their first principal component takes {st['pc1_share']:.2f} of their variance; "
                 "each score's R2 on the other nine given tier 0: "
                 + ", ".join(f"{c} {x:.2f}" for c, x in st["r2_on_other_scores"].items()),
                 "-- the composite's R2 with each biomarker given tier 0: "
                 + ", ".join(f"{b} {x:.3f}" for b, x in st["composite_r2_tier0"].items()),
                 f"-- strong pairs (R2 given tier 0 >= {rep['strong']:.2f}): {len(rep['strong_pairs'])}; "
                 "[biomarker score R2 | p given tier 0 and the other scores | given tier 0 and the other tier-1 nodes "
                 "(s42) | given all others (s42)]"]
        for t in rep["tests"][s0]:
            lines.append(f"   {t['biomarker']} {t['score']} {t['r2_tier0']:.3f} | {t['other_scores']['p']:.4f} | "
                         f"{t['other_tier1']['p']:.4f} | {t['all_others']['p']:.4f}")
        for s, ts in rep["tests"].items():
            if ts:
                lines.append(f"-- s{s}: strong pairs independent given tier 0 and the other scores "
                             f"{np.mean([t['other_scores']['independent'] for t in ts]):.2f}, given tier 0 and the "
                             f"other tier-1 nodes {np.mean([t['other_tier1']['independent'] for t in ts]):.2f}, given "
                             f"all others {np.mean([t['all_others']['independent'] for t in ts]):.2f}")
        for s, sp in rep["sepsets"].items():
            strong = [f"{b} {c}" for b, c, _ in rep["strong_pairs"]]
            got = [sp[k] for k in strong if k in sp]
            if got:
                lines.append(f"-- s{s}: PC's stored sets for the {len(got)} unlinked strong pairs hold another score in "
                             f"{sum(x['other_score'] for x in got)}, another biomarker in "
                             f"{sum(x['other_biomarker'] for x in got)}, a box in {sum(x['box'] for x in got)}")
        lines.append(f"rule R232a: {v['R232a']['reading']} (share {v['R232a']['share']}, {v['R232a']['n']} pairs)")
        for s, per in rep["variants"].items():
            cog, full = per[COG], per["full"]
            lines.append(f"-- s{s}: composite: full sample {cog['full_biomarkers'] or 'no biomarker'}; subsamples "
                         f"{cog['share']:.2f} (" + ", ".join(f"{b} {f:.2f}" for b, f in cog["per_biomarker"].items()
                                                             if f > 0) + "); boxes "
                         + (", ".join(f"{x} {f:.2f}" for x, f in list(cog["boxes"].items())[:3]) or "none")
                         + f"; the ten scores on the same subsamples {full['share']:.2f}")
        for c in rep["scores"]:
            lines.append(f"-- {c} alone: biomarker adjacent in " + "/".join(
                f"{rep['variants'][s][c]['share']:.2f}" for s in rep["variants"]) + " of subsamples (" + ", ".join(
                f"{b} {np.mean([rep['variants'][s][c]['per_biomarker'][b] for s in rep['variants']]):.2f}"
                for b in rep["biomarkers"]) + ")")
        lines.append(f"rule R232b: {v['R232b']['reading']} (" + "/".join(f"{f:.2f}" for f in v["R232b"]["freq"]) + ")")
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
    for k in ("codes", "work", "bank", "stage225-a1"):
        p.add_argument(f"--{k}", required=True)
    for k in ("stage229", "exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors",
              "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=30)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    p.add_argument("--quick", action="store_true", help="PC stand-in test only: 3 subsamples per seed")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
