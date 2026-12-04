"""Stage 119 (rules in HANDOFF section 6, written 4 Dec about 09:15, before this code ran): stages 117b's and 118's
graphs with MMSE as a sink (no edge out of MMSE), on top of stage 115's background knowledge (no edge into age, sex or
APOE4). The user asked for it: "can we also run the graph with MMSE being a sink node? ie it can't have outgoing
edges", then "as quickly as possible".

GROUP charts: stage 117b's state (the two picks' method charts, 11 and 14 units, against their twins); GROUP refs, c64
or c256: stage 118's (the top 14 shared directions). Per key, only the full-sample graphs, which are all the consensus
reads: PC and FCI with the linear test (age as a spline) and the kernel test (age as one column), alpha .01. Each graph
comes in two versions computed on one group test, so the second version reuses the first one's p-values:
    knowledge   stage 115's background knowledge, as in stages 117b and 118 (it must reproduce their edges);
    sink        the same, plus no edge out of each node in --sinks (default: mmse).
causal-learn drops an edge without testing it only when both of its directions are forbidden, and a sink forbids one,
so PC's skeleton cannot change; FCI's can, because its Possible-D-SEP step reads the orientations.

    python sink_graph.py score OUT.json --group charts|refs|c64|c256 --scans CSV --manifest CSV --demographics CSV \
        --apoe CSV --plasma CSV --mmse CSV --codes LABEL=NPZ ... --floors LABEL=NPZ ... [--charts LABEL=NPZ ...] \
        [--sinks mmse] [--jobs 30]
    python sink_graph.py read OUT.json [--summary TXT] [--consensus JSON] [--reference GRAPHS_JSON] [--blocks JSON]
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

import age_check as S
import compare as C
import full_graph as FG
import wide_graph as WG

G = S.G
NODES = FG.NODES
SINKS = ("mmse",)
VERSIONS = ("knowledge", "sink")
ALGORITHMS = ("pc", "fci")
PAIRS = (("linear", "spline"), ("kernel", "single"))
GROUPS = ("charts", "refs", "c64", "c256")
TIERS = ("solid", "majority", "one test")  # drawn, as in stage 117b's consensus
BASE = G.knowledge  # stage 115's: no edge into age, sex or APOE4
CONFIG = {"sinks": SINKS}  # set before the pool forks


def with_sinks(sinks):
    """Stage 115's background knowledge plus no edge out of each sink."""

    def knowledge(names):
        from causallearn.graph.GraphNode import GraphNode

        bk = BASE(names)
        for s in sinks:
            for v in names:
                if v != s:
                    bk.add_forbidden_by_node(GraphNode(s), GraphNode(v))
        return bk

    return knowledge


def discover(z, kind, mode, sinks=SINKS, alpha=S.ALPHA):
    """{(algorithm, version): endpoint matrix}, PC and FCI in both versions on one group test. Stage 117's discover
    functions (unchanged) build their test through S.GroupTest and their knowledge through G.knowledge; both names are
    swapped for the duration and restored."""
    test = S.GroupTest(S.blocks_of(z, mode), kind)
    made = S.GroupTest
    out = {}
    S.GroupTest = lambda blocks, k: test if k == kind else made(blocks, k)
    try:
        for version in VERSIONS:
            G.knowledge = BASE if version == "knowledge" else with_sinks(sinks)
            for algorithm in ALGORITHMS:
                out[(algorithm, version)] = FG.discover(z, algorithm, kind, mode, alpha)
    finally:
        S.GroupTest, G.knowledge = made, BASE
    return out


def job(task):
    key, kind, mode = task
    start = time.time()
    return task, discover(G.STATE[key], kind, mode, CONFIG["sinks"]), time.time() - start


def prepare(group, scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts=None):
    """Stage 117b's state for the charts, stage 118's for the others; returns counts, labels and settings."""
    if group == "charts":
        counts, names, widths, _ = G.prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts)
        return counts, [str(u) for u in G.RULED], {"picks": names, "widths": widths}
    counts, directions = WG.prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors)
    return counts, list(codes), {"directions": directions}


def score_prepared(out, group, counts, labels, extra, sinks=SINKS, jobs=30):
    CONFIG["sinks"] = tuple(sinks)
    todo = sorted(((key, *p) for key in G.STATE for p in PAIRS),
                  key=lambda t: (t[1] != "kernel", -G.STATE[t[0]].shape[0]))  # the slow kernel tasks first
    results, seconds = {}, Counter()
    with mp.get_context("fork").Pool(min(jobs, len(todo))) as pool:
        for i, (task, graphs, sec) in enumerate(pool.imap_unordered(job, todo)):
            results[task] = graphs
            seconds["/".join(task[1:])] += sec
            print(f"{i + 1} of {len(todo)} tasks", flush=True)
    report = {"settings": {"group": group, "nodes": NODES, "labels": labels, "sinks": list(sinks),
                           "versions": list(VERSIONS), "alpha": S.ALPHA, "subsamples": 0,
                           "runs": [f"{a}/{k}/{m}" for a in ALGORITHMS for k, m in PAIRS], **extra},
              "counts": counts, "cpu seconds": {k: round(v) for k, v in seconds.items()},
              "versions": {v: {"graphs": {}} for v in VERSIONS}}
    for key in G.STATE:
        for kind, mode in PAIRS:
            for (algorithm, version), g in results[(key, kind, mode)].items():
                report["versions"][version]["graphs"][f"{key}/{algorithm}/{kind}/{mode}"] = {
                    "n": int(G.STATE[key].shape[0]), "full sample": FG.edges(g)}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def as_report(r, version):
    """One version in stage 118's report layout, for compare.consensus."""
    return {"settings": {"labels": r["settings"]["labels"]}, "graphs": r["versions"][version]["graphs"]}


def replica(r, reference, blocks=None):
    """The knowledge version against the earlier full-sample edges: stage 117b's or 118's graphs, and for the charts'
    PC with the kernel test, stage 115b's blocks.json."""
    ref = json.loads(Path(reference).read_text())["graphs"]
    old = json.loads(Path(blocks).read_text())["graphs"] if blocks else {}
    same, differ, missing = 0, [], 0
    for name, e in r["versions"]["knowledge"]["graphs"].items():
        if name in ref:
            before = sorted(ref[name]["full sample"])
        elif name.endswith("/pc/kernel/single") and f"{name[: -len('/pc/kernel/single')]}/kernel/knowledge@0.01" in old:
            before = FG.old_edges(old[f"{name[: -len('/pc/kernel/single')]}/kernel/knowledge@0.01"])
        else:
            missing += 1
            continue
        if sorted(e["full sample"]) == before:
            same += 1
        else:
            differ.append(name)
    return {"equal": same, "differ": differ, "no reference": missing}


def skeleton(edges):
    return {tuple(sorted((e.split()[0], e.split()[2]))) for e in edges}


def changes(r):
    """Per run: the graphs whose edges change with the sink, and whose adjacencies change."""
    out = {}
    k, s = r["versions"]["knowledge"]["graphs"], r["versions"]["sink"]["graphs"]
    for name in k:
        run = "/".join(name.split("/")[-3:])
        c = out.setdefault(run, {"graphs": 0, "edges change": 0, "adjacencies change": 0})
        c["graphs"] += 1
        c["edges change"] += sorted(k[name]["full sample"]) != sorted(s[name]["full sample"])
        c["adjacencies change"] += skeleton(k[name]["full sample"]) != skeleton(s[name]["full sample"])
    return out


def out_of(edges, node):
    """Edges with anything but an arrowhead at node."""
    bad = []
    for e in edges:
        a, t, b = e.split()
        if (a == node and t[0] != "<") or (b == node and t[2] != ">"):
            bad.append(e)
    return bad


def consensus(r):
    return {v: {a: {s: {k: C.consensus(as_report(r, v), a, s, k) for k in ("code", "twin")} for s in G.SUBSETS}
                for a in ALGORITHMS} for v in VERSIONS}


def fmt(e):
    return f"{e['a']} {e['mark']} {e['b']}"


def read(path, summary=None, consensus_out=None, reference=None, blocks=None):
    r = json.loads(Path(path).read_text())
    s = r["settings"]
    lines = [f"== Stage 119, {s['group']}: full-sample graphs with and without {', '.join(s['sinks'])} as a sink "
             f"(labels {', '.join(s['labels'])}; alpha {s['alpha']})",
             "   subjects: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items()),
             "   cpu seconds: " + ", ".join(f"{k} {v}" for k, v in r["cpu seconds"].items())]
    if reference:
        c = replica(r, reference, blocks)
        lines.append(f"   replica (knowledge version against the earlier run): {c['equal']} graphs equal, "
                     f"{len(c['differ'])} differ{': ' + ', '.join(c['differ']) if c['differ'] else ''}, "
                     f"{c['no reference']} without a reference")
    bad = [(n, out_of(e["full sample"], x)) for n, e in r["versions"]["sink"]["graphs"].items() for x in s["sinks"]]
    bad = [(n, b) for n, b in bad if b]
    lines.append(f"   sink version, edges out of a sink: {sum(len(b) for _, b in bad)}"
                 + (" (" + "; ".join(f"{n}: {', '.join(b)}" for n, b in bad) + ")" if bad else ""))
    lines.append("   with the sink, per run: graphs whose edges change | whose adjacencies change (of all)")
    for run, c in changes(r).items():
        lines.append(f"     {run:18s} {c['edges change']:2d} | {c['adjacencies change']:2d} (of {c['graphs']})")
    cons = consensus(r)
    lines.append("\n-- consensus (stage 118's tiers over labels x views x the two tests), knowledge -> sink; "
                 "edges drawn (solid, majority, one test)")
    for algorithm in ALGORITHMS:
        for subset in G.SUBSETS:
            for kind in ("code", "twin"):
                before = {(e["a"], e["b"]): e for e in cons["knowledge"][algorithm][subset][kind] if e["tier"] in TIERS}
                after = {(e["a"], e["b"]): e for e in cons["sink"][algorithm][subset][kind] if e["tier"] in TIERS}
                kept = [p for p in after if p in before]
                same = [fmt(after[p]) for p in kept if after[p]["mark"] == before[p]["mark"] and after[p]["tier"] == before[p]["tier"]]
                moved = [f"{fmt(before[p])} ({before[p]['tier']}) -> {after[p]['mark']} ({after[p]['tier']})" for p in kept
                         if after[p]["mark"] != before[p]["mark"] or after[p]["tier"] != before[p]["tier"]]
                lines.append(f"   {algorithm.upper()} {subset:7s} {kind}: unchanged: {'; '.join(same) or '-'}")
                if moved:
                    lines.append("      changed: " + "; ".join(moved))
                added = [f"{fmt(after[p])} ({after[p]['tier']})" for p in after if p not in before]
                dropped = [f"{fmt(before[p])} ({before[p]['tier']})" for p in before if p not in after]
                if added:
                    lines.append("      added: " + "; ".join(added))
                if dropped:
                    lines.append("      dropped: " + "; ".join(dropped))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    if consensus_out:
        Path(consensus_out).write_text(json.dumps({"settings": {k: s[k] for k in ("group", "labels", "sinks")},
                                                   "consensus": cons}, indent=1) + "\n")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--group", choices=GROUPS, required=True)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name}", type=Path, required=True)
    for name in ("codes", "floors"):
        s.add_argument(f"--{name}", nargs="+", required=True)
    s.add_argument("--charts", nargs="+")
    s.add_argument("--sinks", nargs="+", default=list(SINKS))
    s.add_argument("--jobs", type=int, default=30)
    r = sub.add_parser("read")
    r.add_argument("report", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--consensus", type=Path)
    r.add_argument("--reference", type=Path, help="stage 117b's graphs_117b.json or stage 118's graphs.json")
    r.add_argument("--blocks", type=Path, help="stage 115b's blocks.json (the charts' PC with the kernel test)")
    a = p.parse_args()
    if a.cmd == "score":
        if (a.group == "charts") != bool(a.charts):
            raise SystemExit("--charts goes with --group charts, and only with it")
        if any(x not in NODES for x in a.sinks):
            raise SystemExit(f"a sink must be one of {NODES}")
        charts = G.named(a.charts) if a.charts else None
        counts, labels, extra = prepare(a.group, a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse,
                                        G.named(a.codes), G.named(a.floors), charts)
        score_prepared(a.out, a.group, counts, labels, extra, a.sinks, a.jobs)
        read(a.out)
    else:
        read(a.report, a.summary, a.consensus, a.reference, a.blocks)


if __name__ == "__main__":
    sys.exit(main())
