"""Stage 225, amendment A3 (score225_a2.py with --test fisherz|rcit|rankz; rankz = Fisher z on rank-normal scores).
Amendment A2 (score225_a1.py with --no-biomarkers: A1's subjects, the biomarker nodes left out).
Amendment A1 (rules in causal/stage225/NOTES.md; A1 written after the 70% result, before any 40% result):
score225.py with --coverage, --min-cases and the drop rule "the kept clinical variable whose removal adds the most
complete cases"; otherwise unchanged. Stage 225: a tiered PC graph on
one node per box (its first shared T1-FLAIR direction, stage 221's shared part; the 32 boxes most stable across seeds)
with age, sex, APOE4, biomarkers and cognition; box-cognition adjacencies against a permutation null (R225 (a)) and
across seeds (R225 (b)); the global-atrophy check, the edges and the nodes' names described.

Reused unchanged: stage 90's adni_width (unseen_variates, set_held; the PC's copy in stage221/), stage 221's score221
(load_export, cv_r2, name_block, names_37), stage 156's region_adni, stage 179's score179 (subjects_156); causal-learn's
pc with BackgroundKnowledge.

    python score225.py OUT.json --codes DIR --work WORK --bank BANK [--exports156 ... --freesurfer ...] [--jobs 30]
        [--perms 50] [--min-cases 500] [--subjects-from-bank]
    python score225.py rules OUT.json [--summary TXT]

Everything in OUT.json is an aggregate; no per-subject value leaves the job.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
N_BOXES = 32
ALPHA = 0.01
COVERAGE = 0.70
MIN_CASES = 500
PERMS = 50
SEED = 225
TIER0 = ("age", "male", "apoe4")
TIER1 = ("ptau217", "ab42_40", "nfl", "gfap", "csf_abeta42", "csf_ptau", "csf_tau", "tau_meta_temporal", "tau_entorhinal")
TIER2 = ("mmse", "adas13", "cdrsb", "faq", "moca", "ravlt_immediate", "ravlt_delayed", "logical_memory_delayed",
         "animal_fluency", "trails_b")


# --- image nodes (no labels) ----------------------------------------------------------------------------------------


def first_direction(t1_tr, fl_tr, t1_ho, fl_ho):
    """Stage 221's shared part of one box (the same call), and the T1 view of its kept direction with the highest
    held-out agreement, for every bank subject (training then held-out rows). None if nothing is shared."""
    import adni_width as W
    import chart_check as C

    W.set_held(len(t1_tr))
    u_train, u_test, _, _, info = W.unseen_variates(np.stack([t1_tr, fl_tr]), np.stack([t1_ho, fl_ho]),
                                                    np.random.default_rng(0))
    agree, null = info["unseen_agreement"], info["unseen_null95"]
    keep = [j for j in range(len(agree)) if agree[j] > max(C.AGREE, null[j])]
    if len(keep) != info["kept"] or not keep:
        return None, 0.0
    col = int(np.argmax([agree[j] for j in keep]))
    return np.concatenate([u_train[0][:, col], u_test[0][:, col]]), float(agree[keep[col]])


def seed_stability(nodes, held):
    """Per box: mean over seed pairs of |r| between the seeds' first directions on the held-out subjects."""
    out = {}
    for b in nodes[SEEDS[0]]:
        if not all(b in nodes[s] for s in SEEDS):
            continue
        rs = [abs(np.corrcoef(nodes[s1][b][held], nodes[s2][b][held])[0, 1])
              for i, s1 in enumerate(SEEDS) for s2 in SEEDS[i + 1:]]
        out[b] = float(np.mean(rs))
    return out


def align(nodes, boxes, held):
    """Each seed's node signed to agree with seed 42 on the held-out subjects."""
    for s in SEEDS[1:]:
        for b in boxes:
            if np.corrcoef(nodes[s][b][held], nodes[SEEDS[0]][b][held])[0, 1] < 0:
                nodes[s][b] = -nodes[s][b]
    return nodes


def global_factor(nodes_s, train):
    """First principal component of every box's first direction (standardized on the training subjects)."""
    x = np.column_stack([nodes_s[b] for b in sorted(nodes_s)])
    x = (x - x[train].mean(0)) / x[train].std(0)
    _, _, vt = np.linalg.svd(x[train], full_matrices=False)
    return x @ vt[0]


# --- clinical nodes and the subjects used ---------------------------------------------------------------------------


def clinical_table(labels, labnames, base, coverage=COVERAGE, min_cases=MIN_CASES):
    """The kept clinical variables (name -> column) and the complete-case mask, by the rules: observed in at least
    `coverage` of the subjects; then (A1) the kept clinical variable whose removal adds the most complete cases dropped
    until min_cases remain."""
    cols = {"age": base[:, 0], "male": base[:, 1]}
    for j, name in enumerate(labnames[:labels.shape[1]]):
        if name in TIER0 + TIER1 + TIER2:
            cols[name] = labels[:, j]
    observed = {k: float(np.isfinite(v).mean()) for k, v in cols.items()}
    kept = [k for k in TIER0 + TIER1 + TIER2 if k in cols and observed[k] >= coverage]
    dropped = {k: f"observed {observed[k]:.2f}" for k in TIER0 + TIER1 + TIER2 if k in cols and k not in kept}
    while True:
        ok = np.all([np.isfinite(cols[k]) for k in kept], axis=0) if kept else np.ones(len(base), bool)
        if ok.sum() >= min_cases or not kept:
            break
        # (A1) the removal unit is a panel: the kept clinical variables missing for exactly the same subjects
        panels = {}
        for k in kept:
            if k not in ("age", "male"):
                panels.setdefault(np.isfinite(cols[k]).tobytes(), []).append(k)
        if not panels:
            break

        def cases_without(panel):
            rest = [c for c in kept if c not in panel]
            return int(np.all([np.isfinite(cols[c]) for c in rest], axis=0).sum()) if rest else len(base)
        worst = max(panels.values(), key=lambda pn: (cases_without(pn), -observed[pn[0]], pn[0]))
        for k in worst:
            kept.remove(k)
            dropped[k] = f"dropped for complete cases with its panel {worst} (observed {observed[k]:.2f})"
    return {k: cols[k] for k in kept}, ok, observed, dropped


# --- PC -------------------------------------------------------------------------------------------------------------


def tier_of(name):
    if name in TIER0:
        return 0
    if name in TIER2:
        return 2
    return 1


def rank_normal(data):
    """Each column replaced by the normal scores of its ranks (ties averaged)."""
    from scipy.stats import norm, rankdata

    return np.column_stack([norm.ppf((rankdata(c) - 0.5) / len(c)) for c in data.T])


def run_pc(data, names, alpha=ALPHA, test="fisherz"):
    """causal-learn's PC (Fisher z, stable) with the tiers as background knowledge: no edge into tier 0 (nor within
    it), none from tier 2 into tiers 0 or 1. Returns the adjacency set {frozenset(a, b)} and the edge marks."""
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    nodes = [GraphNode(f"X{i + 1}") for i in range(len(names))]
    bk = BackgroundKnowledge()
    for node, name in zip(nodes, names):
        bk.add_node_to_tier(node, tier_of(name))
    bk.forbid_within_tier(0)
    if test == "rankz":
        data, test = rank_normal(data), "fisherz"
    z = (data - data.mean(0)) / data.std(0)
    cg = pc(z, alpha, test, stable=True, background_knowledge=bk, show_progress=False)
    g = cg.G.graph
    adj, edges = set(), []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if g[i, j] != 0 or g[j, i] != 0:
                adj.add(frozenset((names[i], names[j])))
                mark = "->" if (g[i, j] == -1 and g[j, i] == 1) else "<-" if (g[i, j] == 1 and g[j, i] == -1) else "--"
                edges.append([names[i], mark, names[j]])
    return adj, edges


def box_cognition(adj):
    return sorted(tuple(sorted(e)) for e in adj
                  if sum(n.startswith("box") for n in e) == 1 and any(n in TIER2 for n in e))


def permuted_count(data, names, box_cols, seed, test="fisherz"):
    rng = np.random.default_rng(seed)
    x = data.copy()
    x[:, box_cols] = x[rng.permutation(len(x))][:, box_cols]
    return len(box_cognition(run_pc(x, names, test=test)[0]))


def verdict(per_seed):
    a_seeds = [s for s in SEEDS if per_seed[str(s)]["observed"] > per_seed[str(s)]["null95"]]
    found = {}
    for s in SEEDS:
        for e in per_seed[str(s)]["box_cognition"]:
            found.setdefault(tuple(e), set()).add(s)
    share = float(np.mean([len(v) >= 2 for v in found.values()])) if found else 0.0
    a, b = len(a_seeds) >= 2, bool(found) and share >= 0.5
    return {"a_seeds": a_seeds, "beyond_chance": a, "found_in_two": share, "n_adjacencies": len(found), "stable": b,
            "verdict": "a stable box-to-cognition graph" if a and b else "edges, not stable" if a
            else "no box-to-cognition graph"}


# --- the job --------------------------------------------------------------------------------------------------------


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S
    import score221 as S21

    report = {"stage": 225, "amendment": "A3", "test": a.test, "no_biomarkers": a.no_biomarkers, "part": "adni", "alpha": ALPHA, "boxes": N_BOXES, "perms": a.perms,
              "coverage": a.coverage, "min_cases": a.min_cases}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 225 stops: {reason}")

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
        delayed(first_direction)(codes[s][0][train, b], codes[s][1][train, b], codes[s][0][held, b],
                                 codes[s][1][held, b]) for s, b in tasks)
    del codes
    nodes, agreement = {s: {} for s in SEEDS}, {s: {} for s in SEEDS}
    for (s, b), (v, ag) in zip(tasks, res):
        if v is not None:
            nodes[s][b], agreement[s][b] = v, ag
    stab = seed_stability(nodes, held)
    boxes = sorted(sorted(stab, key=lambda b: -stab[b])[:N_BOXES])
    nodes = align(nodes, boxes, held)
    report["selection"] = {"stability": {str(b): stab[b] for b in boxes},
                           "stability_all": {"median": float(np.median(list(stab.values()))),
                                             "cut": float(min(stab[b] for b in boxes))},
                           "first_agreement": {str(b): [agreement[s][b] for s in SEEDS] for b in boxes}}
    print(f"nodes: the {len(boxes)} most stable boxes (cross-seed |r| >= {report['selection']['stability_all']['cut']:.3f})",
          flush=True)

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
    clin, ok, observed, dropped = clinical_table(labels, list(R.STEP_C_LABELS), base, coverage=a.coverage,
                                                 min_cases=a.min_cases)
    if a.no_biomarkers:  # A2: A1's complete cases, without the biomarker nodes
        report["biomarkers_left_out"] = [c for c in clin if c in TIER1]
        clin = {c: v for c, v in clin.items() if c not in TIER1}
    report["clinical"] = {"kept": list(clin), "observed": observed, "dropped": dropped, "subjects": int(ok.sum()),
                          "of": int(len(ok))}
    if ok.sum() < a.min_cases or not any(k in TIER2 for k in clin):
        stop(f"too few complete cases or no cognition kept ({int(ok.sum())} subjects; kept {list(clin)})")
    print(f"clinical: {list(clin)} on {int(ok.sum())} complete cases", flush=True)

    flat = [c for c in clin if np.nanstd(clin[c][ok]) == 0]
    if flat:
        stop(f"clinical variables constant on the complete cases: {flat}")
    box_names = [f"box{b:03d}" for b in boxes]
    names = box_names + list(clin)
    box_cols = list(range(len(boxes)))
    per_seed, edges_all, glob = {}, {}, {}
    for s in SEEDS:
        data = np.column_stack([nodes[s][b][rows] for b in boxes] + [clin[c] for c in clin])[ok]
        adj, edges = run_pc(data, names, test=a.test)
        null = Parallel(n_jobs=a.jobs, backend="loky")(
            delayed(permuted_count)(data, names, box_cols, SEED * 1000 + s * 100 + p, a.test) for p in range(a.perms))
        bc = box_cognition(adj)
        per_seed[str(s)] = {"observed": len(bc), "null": [int(x) for x in null],
                            "null95": float(np.percentile(null, 95)), "box_cognition": [list(e) for e in bc],
                            "edges": edges}
        g = global_factor(nodes[s], train)[rows][ok]
        adj_g, _ = run_pc(np.column_stack([data, g]), names + ["global"], test=a.test)
        glob[str(s)] = {"box_cognition": [list(e) for e in box_cognition(adj_g)],
                        "global_to_cognition": sorted(next(iter(e - {"global"})) for e in adj_g
                                                      if "global" in e and any(n in TIER2 for n in e))}
        for e in edges:
            edges_all.setdefault(" ".join(sorted((e[0], e[2]))), []).append(s)
        print(f"s{s}: {len(bc)} box-cognition adjacencies (null 95th {per_seed[str(s)]['null95']:.1f}); with the "
              f"global factor {len(glob[str(s)]['box_cognition'])}", flush=True)
    report["graphs"] = per_seed
    report["global_check"] = glob
    report["edges_seeds"] = {k: v for k, v in sorted(edges_all.items())}
    report["biomarker_edges"] = {k: v for k, v in sorted(edges_all.items())
                                 if any(n in TIER1 for n in k.split())}
    report["r225"] = verdict(per_seed)
    save()

    groups = R.column_groups()
    unique = R.unique_parts(z, groups, a.jobs)
    acq = np.asarray(inputs["acq"], np.float64) if "acq" in inputs.files else np.zeros((len(z), 0))
    named = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(S21.name_block)(nodes[SEEDS[0]][b][rows][:, None], z, unique, base, acq, labels, S21.names_37(),
                                list(R.STEP_C_LABELS)) for b in boxes)
    report["naming"] = {f"box{b:03d}": nm for b, (nm, _) in zip(boxes, named)}
    report["cross_seed_r"] = {f"box{b:03d}": [float(np.corrcoef(nodes[s1][b][held], nodes[s2][b][held])[0, 1])
                                               for i, s1 in enumerate(SEEDS) for s2 in SEEDS[i + 1:]] for b in boxes}
    save()
    print(f"R225: {report['r225']['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 225: stopped: {rep['stopped']}\n"
    else:
        c, r = rep["clinical"], rep["r225"]
        lines = [f"== Stage 225 A3, test {rep['test']} (coverage {rep['coverage']}, floor {rep['min_cases']}), ADNI: tiered PC (alpha {rep['alpha']}) on the first shared direction of the {rep['boxes']} "
                 f"most seed-stable boxes with the clinical variables; {c['subjects']} of {c['of']} subjects (complete cases)",
                 f"-- boxes: cross-seed |r| of the first direction at least {rep['selection']['stability_all']['cut']:.3f} "
                 f"(median over all boxes {rep['selection']['stability_all']['median']:.3f}): "
                 + ", ".join(sorted(rep["selection"]["stability"])),
                 f"-- clinical kept: {', '.join(c['kept'])}",
                 f"-- left out: " + "; ".join(f"{k} ({v})" for k, v in c["dropped"].items())]
        for s, g in rep["graphs"].items():
            lines.append(f"-- s{s}: {g['observed']} box-cognition adjacencies; permuted median "
                         f"{np.median(g['null']):.0f}, 95th {g['null95']:.1f}; with the global factor "
                         f"{len(rep['global_check'][s]['box_cognition'])} (global adjacent to: "
                         f"{', '.join(rep['global_check'][s]['global_to_cognition']) or 'none'})")
            lines.append("   " + "; ".join(f"{a}-{b}" for a, b in g["box_cognition"]))
        multi = [k for k, v in rep["edges_seeds"].items() if len(v) >= 2 and k.count("box") == 1]
        lines.append(f"-- edges with one box end found in 2+ seeds: " + "; ".join(multi))
        lines.append("-- edges with a biomarker end (seeds): " + ("; ".join(f"{k} {v}" for k, v in
                     rep.get("biomarker_edges", {}).items()) or "none"))
        for b, nm in rep.get("naming", {}).items():
            own, raw = nm["own"][0], nm["raw"][0]
            lines.append(f"-- {b}: best own part {own[0]} R2 {own[1]:.2f}; measure {raw[0]} R2 {raw[1]:.2f}; age "
                         f"{(nm['age'] or 0):.2f}; acquisition {(nm['acquisition_r2'] or 0):.2f}")
        lines.append(f"rule R225: (a) beyond chance in seeds {r['a_seeds']} -> {r['beyond_chance']}; (b) of "
                     f"{r['n_adjacencies']} box-cognition adjacencies, {r['found_in_two']:.0%} found in two seeds -> "
                     f"{r['stable']}; verdict: {r['verdict']}")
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
    for k in ("codes", "work", "bank"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=30)
    p.add_argument("--perms", type=int, default=PERMS)
    p.add_argument("--min-cases", type=int, default=300)
    p.add_argument("--coverage", type=float, default=0.40)
    p.add_argument("--test", choices=("fisherz", "rcit", "rankz"), default="rcit")
    p.add_argument("--no-biomarkers", action="store_true", help="A2: A1's subjects without the biomarker nodes")
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
