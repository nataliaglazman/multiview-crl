"""Stage 237 (rules in causal/stage237/NOTES.md, written before any subsample result): with the two tau PET measures
merged into one tier-1 node, does PC link it to cognition across 80% subsamples of stage 225 A1's 40% graph (303
subjects)? Stage 232 found the links in the full sample (post hoc, exact from its returned correlation matrices).

The merged node is the standardized sum of the two z-scored measures (their first principal component), fitted on the
303 subjects. Per seed (42, 1, 2), on the full sample and on stage 232's own 100 random 80% subsamples:
- b: the composite cognition node (score232's first principal component of the ten scores) in place of the scores;
  R237b reads how often the merged node is adjacent to it;
- a: the ten scores kept; R237a reads how often the merged node is adjacent to at least one score;
- b0: stage 232's composite graph, unmerged, for gate G2 and the paired change.

Gate G1: A1's boxes, clinical variables, 303 subjects and graphs rebuilt edge for edge, and each seed's correlation
matrix of the 51 nodes equal to stage 232's returned one within 1e-9. Gate G2: b0 gives stage 232's composite shares
exactly, so the subsamples and the data are stage 232's.

Reused unchanged: score232 (build_nodes, run_pc_t, draw, composite, bio_adjacent, tier_of, SEED), score226 (box_name,
is_box), score225 (TIER1, TIER2, SEEDS, ALPHA), score225_a1 (clinical_table), and through score232's build_nodes
score221, region_adni and score179.

    python score237.py OUT.json --codes DIR --work WORK --bank BANK --stage225-a1 A1.json --stage232 S232.json
        [--merge tau_meta_temporal,tau_entorhinal] [--jobs 30] [--quick]
    python score237.py rules OUT.json [--summary rules.txt]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import score225 as S225
import score232 as S

SEEDS = S225.SEEDS
PAIR = ("tau_meta_temporal", "tau_entorhinal")
TAU = "tau_pet"  # the merged node (tier 1: score225.tier_of puts any name outside tiers 0 and 2 there)
ROBUST, FRAGILE = 0.70, 0.50  # R237a, R237b: as R232b, R229c and R226d
RESAMPLES = 100
CORR_TOL = 1e-9


def merge_rows(data, names, pair=PAIR, name=TAU):
    """The two measures in `pair` replaced, at the first one's place, by the standardized sum of their z-scores."""
    i, j = names.index(pair[0]), names.index(pair[1])
    z = (data[:, [i, j]] - data[:, [i, j]].mean(0)) / data[:, [i, j]].std(0)
    m = z.sum(1)
    m = (m - m.mean()) / m.std()
    keep = [k for k in range(len(names)) if k != j]
    out = data[:, keep].copy()
    nm = [names[k] for k in keep]
    out[:, nm.index(pair[0])] = m
    nm[nm.index(pair[0])] = name
    return out, nm


def variants(data, names, comp, pair=PAIR):
    """b0 (stage 232's composite graph, column for column), b (merged, composite) and a (merged, ten scores)."""
    scores = [c for c in names if S.tier_of(c) == 2]
    keep = [k for k, c in enumerate(names) if S.tier_of(c) != 2]
    md, mn = merge_rows(data, names, pair)
    keep_m = [k for k, c in enumerate(mn) if S.tier_of(c) != 2]
    return {"b0": (np.column_stack([data[:, keep], comp]), [names[k] for k in keep] + [S.COG], {S.COG}),
            "b": (np.column_stack([md[:, keep_m], comp]), [mn[k] for k in keep_m] + [S.COG], {S.COG}),
            "a": (md, mn, set(scores))}


def read_graph(data, names, bio, targets, idx):
    """One graph on the given rows (all if idx is None): the biomarkers adjacent to the target(s), the targets the
    merged node is adjacent to, the boxes adjacent to the target(s), and (full sample only) the kept edges."""
    adj, edges, _ = S.run_pc_t(data if idx is None else data[idx], names)
    tau_to = sorted({x for e in adj if TAU in e for x in e if x in targets})
    boxes = sorted({x for e in adj for x in e if S.S226.is_box(x) and (e - {x}) & targets})
    keep = [list(e) for e in edges if e[0] in targets or e[2] in targets or e[0] in bio or e[2] in bio]
    return S.bio_adjacent(adj, bio, targets), tau_to, boxes, keep if idx is None else None


def verdict(freqs):
    if sum(f >= ROBUST for f in freqs) >= 2:
        return "robust"
    if sum(f < FRAGILE for f in freqs) >= 2:
        return "fragile"
    return "moderate"


def summarize(full, subs, bio, targets):
    """Shares over the subsamples: f (the merged node adjacent to a target), per biomarker, per target, per box."""
    n = len(subs)
    boxes = {}
    for _, _, bx, _ in subs:
        for x in bx:
            boxes[x] = boxes.get(x, 0) + 1
    return {"full_biomarkers": full[0], "full_tau_to": full[1], "full_boxes": full[2], "full_edges": full[3],
            "f": float(np.mean([bool(t) for _, t, _, _ in subs])),
            "any_biomarker": float(np.mean([bool(b) for b, _, _, _ in subs])),
            "per_biomarker": {b: float(np.mean([b in x for x, _, _, _ in subs])) for b in bio},
            "per_target": {c: float(np.mean([c in t for _, t, _, _ in subs])) for c in sorted(targets)},
            "boxes": {x: c / n for x, c in sorted(boxes.items(), key=lambda kv: -kv[1])},
            "linked": [bool(t) for _, t, _, _ in subs], "any_linked": [bool(b) for b, _, _, _ in subs]}


def score(out, a):
    import score225_a1 as A1
    from joblib import Parallel, delayed

    t0 = time.time()
    ref40 = json.loads(Path(a.stage225_a1).read_text())
    ref232 = json.loads(Path(a.stage232).read_text())
    resamples = 3 if a.quick else RESAMPLES
    pair = tuple(a.merge.split(","))
    report = {"stage": 237, "part": "adni", "alpha": S225.ALPHA, "quick": bool(a.quick), "resamples": resamples,
              "subsample": S.SUBSAMPLE, "pair": list(pair), "merged": TAU, "gate": {}}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 237 stops: {reason}")

    if "stopped" in ref232 or ref232.get("resamples") != resamples:
        stop(f"G2: stage 232's result is unusable here (stopped, or {ref232.get('resamples')} subsamples, not {resamples})")
    try:
        nodes, boxes, rows, base, labels, labnames = S.build_nodes(a)
    except (ValueError, OSError, KeyError) as e:
        stop(str(e))
    ref_boxes = sorted(int(b) for b in ref40["selection"]["stability"])
    report["gate"]["boxes_equal"] = boxes == ref_boxes
    if boxes != ref_boxes:
        stop(f"G1: the 32 boxes differ from A1's ({boxes} against {ref_boxes})")
    clin, ok, _, _ = A1.clinical_table(labels, labnames, base, coverage=ref40["coverage"], min_cases=ref40["min_cases"])
    if list(clin) != ref40["clinical"]["kept"] or int(ok.sum()) != ref40["clinical"]["subjects"]:
        stop(f"G1: the clinical variables or subjects differ from A1's ({list(clin)} on {int(ok.sum())})")
    names = [S.S226.box_name(b) for b in boxes] + list(clin)
    data = {s: np.column_stack([nodes[s][b][rows] for b in boxes] + [clin[c] for c in clin])[ok] for s in SEEDS}
    del nodes
    same = {str(s): S.run_pc_t(data[s], names)[1] == ref40["graphs"][str(s)]["edges"] for s in SEEDS}
    report["gate"]["graphs_equal"] = same
    if not all(same.values()):
        stop(f"G1: the rebuilt graphs differ from A1's ({same})")
    if names != ref232["corr"]["names"]:
        stop("G1: the node names differ from stage 232's")
    dc = {str(s): float(np.abs(np.corrcoef(data[s].T) - np.array(ref232["corr"]["by_seed"][str(s)])).max())
          for s in SEEDS}
    report["gate"]["corr_max_difference"] = dc
    if max(dc.values()) > CORR_TOL:
        stop(f"G1: the correlation matrices differ from stage 232's ({dc})")
    if not set(pair) <= set(clin):
        stop(f"G1: the pair to merge {pair} is not among A1's clinical variables")
    bio = [c for c in clin if c in S225.TIER1]
    scores = [c for c in clin if c in S225.TIER2]
    bio_m = [TAU if c == pair[0] else c for c in bio if c != pair[1]]
    n = len(data[SEEDS[0]])
    comp, _, _ = S.composite(data[SEEDS[0]][:, [names.index(c) for c in scores]], names=scores)
    report.update({"subjects": n, "biomarkers": bio, "biomarkers_merged": bio_m, "scores": scores})
    print(f"G1: A1's boxes, subjects ({n}), graphs and stage 232's correlation matrices rebuilt exactly "
          f"({time.time() - t0:.0f} s)", flush=True)

    runs = {}
    for s in SEEDS:
        var = variants(data[s], names, comp, pair)
        todo = [(v, r) for v in var for r in [None] + list(range(resamples))]
        res = Parallel(n_jobs=a.jobs, backend="loky")(
            delayed(read_graph)(var[v][0], var[v][1], bio if v == "b0" else bio_m, var[v][2],
                                None if r is None else S.draw(n, [S.SEED, int(s), 0, r])) for v, r in todo)
        per = {}
        for v in var:
            got = [x for (vv, r), x in zip(todo, res) if vv == v]
            per[v] = summarize(got[0], got[1:], bio if v == "b0" else bio_m, var[v][2])
        runs[str(s)] = per
        print(f"s{s}: {len(todo)} graphs ({time.time() - t0:.0f} s)", flush=True)
    report["variants"] = runs
    g2 = {}
    for s in SEEDS:
        want = ref232["variants"][str(s)][S.COG]
        got = runs[str(s)]["b0"]
        g2[str(s)] = got["any_biomarker"] == want["share"] and got["per_biomarker"] == want["per_biomarker"]
    report["gate"]["b0_equal_232"] = g2
    if not all(g2.values()):
        stop(f"G2: the unmerged composite graph does not give stage 232's shares ({g2})")
    for s in SEEDS:
        b, b0 = runs[str(s)]["b"]["linked"], runs[str(s)]["b0"]["any_linked"]
        runs[str(s)]["paired"] = {"merged_only": int(sum(x and not y for x, y in zip(b, b0))),
                                  "unmerged_only": int(sum(y and not x for x, y in zip(b, b0))),
                                  "both": int(sum(x and y for x, y in zip(b, b0)))}
    fb = [runs[str(s)]["b"]["f"] for s in SEEDS]
    fa = [runs[str(s)]["a"]["f"] for s in SEEDS]
    report["verdicts"] = {"R237b": {"freq": fb, "reading": verdict(fb)}, "R237a": {"freq": fa, "reading": verdict(fa)}}
    report["seconds"] = round(time.time() - t0)
    save()
    print(f"R237: b {verdict(fb)} ({fb}); a {verdict(fa)} ({fa})", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 237: stopped: {rep['stopped']}\n"
    else:
        g, v = rep["gate"], rep["verdicts"]
        lines = [f"== Stage 237, ADNI: gate G1 {g['boxes_equal'] and all(g['graphs_equal'].values())} (graphs "
                 f"{g['graphs_equal']}; correlation matrices within {max(g['corr_max_difference'].values()):.1e} of "
                 f"stage 232's); G2 {all(g['b0_equal_232'].values())}; {rep['subjects']} subjects; {rep['resamples']} "
                 f"subsamples of {rep['subsample']:.0%} per seed; merged {rep['pair']} into {rep['merged']}"]
        for s, per in rep["variants"].items():
            b, a0, b0, pr = per["b"], per["a"], per["b0"], per["paired"]
            lines.append(f"-- s{s} b (composite, merged): full sample {b['full_biomarkers'] or 'no biomarker'} "
                         f"(boxes {b['full_boxes']}); merged node adjacent in {b['f']:.2f} of subsamples; any biomarker "
                         f"{b['any_biomarker']:.2f} (" + ", ".join(f"{x} {f:.2f}" for x, f in b["per_biomarker"].items()
                                                                    if f > 0) + "); boxes "
                         + (", ".join(f"{x} {f:.2f}" for x, f in list(b["boxes"].items())[:3]) or "none"))
            lines.append(f"   unmerged on the same subsamples (stage 232): any biomarker {b0['any_biomarker']:.2f}; paired: "
                         f"merged only {pr['merged_only']}, unmerged only {pr['unmerged_only']}, both {pr['both']}")
            lines.append(f"-- s{s} a (ten scores, merged): full sample merged node - {a0['full_tau_to'] or 'no score'}; "
                         f"adjacent to a score in {a0['f']:.2f} of subsamples (" + ", ".join(
                             f"{x} {f:.2f}" for x, f in a0["per_target"].items() if f > 0) + "); any biomarker "
                         f"{a0['any_biomarker']:.2f} (" + ", ".join(f"{x} {f:.2f}" for x, f in a0["per_biomarker"].items()
                                                                     if f > 0) + ")")
        lines.append(f"rule R237b: {v['R237b']['reading']} (" + "/".join(f"{f:.2f}" for f in v["R237b"]["freq"]) + ")")
        lines.append(f"rule R237a: {v['R237a']['reading']} (" + "/".join(f"{f:.2f}" for f in v["R237a"]["freq"]) + ")")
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
    for k in ("codes", "work", "bank", "stage225-a1", "stage232"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--merge", default=",".join(PAIR))
    p.add_argument("--jobs", type=int, default=30)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    p.add_argument("--quick", action="store_true", help="PC stand-in test only: 3 subsamples per seed")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
