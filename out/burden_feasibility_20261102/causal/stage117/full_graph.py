"""Stage 117b (rules in HANDOFF section 6, written 3 Dec about 23:30, before this code ran): stage 117's graphs with
every edge saved, and FCI.

Stage 117's data and tests, imported unchanged (age_check: the spline age block, the group test and the safe linear
test; block_graph, through it: the kernel test and the subsamples). Per subset, pick, view, code and twin, on all rows
and 50 subsamples of 80%, alpha .01, background knowledge on:

    pc/linear/spline   pc/linear/single (the replica of 115b's linear graphs)   fci/linear/spline   fci/kernel/single

PC with the kernel test is 115b's. Saved: every pair's edge-type counts over the subsamples and every full-sample edge.
An edge type reads left to right in node order: '-' tail, '<' or '>' arrowhead, 'o' circle (FCI's undetermined end);
so "age --> nfl", "image <-> mmse", "education o-> mmse".

    python full_graph.py score OUT.json --scans CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV \
        --mmse CSV --codes NAME=NPZ ... --floors NAME=NPZ ... --charts NAME=NPZ ... [--jobs 30] [--subsamples 50]
    python full_graph.py read OUT.json [--summary TXT] [--reference STAGE115B_BLOCKS_JSON]
"""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

import age_check as S

G, B = S.G, S.B
NODES = S.NODES
RUNS = (("pc", "linear", "spline"), ("pc", "linear", "single"), ("fci", "linear", "spline"),
        ("fci", "kernel", "single"))
LEFT, RIGHT = {-1: "-", 1: "<", 2: "o"}, {-1: "-", 1: ">", 2: "o"}


def edge_type(g, i, j):
    """The edge between nodes i < j as text: the mark at i, a dash, the mark at j (g[a, b] is the mark at a)."""
    return f"{LEFT[int(g[i, j])]}-{RIGHT[int(g[j, i])]}"


def flip(t):
    return t[::-1].translate(str.maketrans("<>", "><"))


def edges(g):
    n = len(g)
    return [f"{NODES[i]} {edge_type(g, i, j)} {NODES[j]}" for i in range(n) for j in range(i + 1, n) if g[i, j] != 0]


def cit(test):
    """Stage 117's group test as a causal-learn test object (FCI's adjacency search checks the type); it uses only
    the call and the method name, and the group test keeps its own cache."""
    from causallearn.utils.cit import CIT_Base

    class GroupCIT(CIT_Base):
        def __init__(self):
            self.method = test.method

        def __call__(self, X, Y, condition_set=None):
            return test(X, Y, () if condition_set is None else condition_set)

    return GroupCIT()


def discover(z, algorithm, kind, mode, alpha=S.ALPHA, knowledge=True):
    """causal-learn's PC (stage 117's discover) or FCI with stage 117's group test; the endpoint matrix."""
    if algorithm == "pc":
        if not knowledge:
            raise ValueError("PC runs with the background knowledge here, as in stage 117")
        return S.discover(z, mode, kind, alpha)
    import causallearn.search.ConstraintBased.FCI as F

    test = cit(S.GroupTest(S.blocks_of(z, mode), kind))
    factory = F.CIT
    F.CIT = lambda data, method, **kwargs: test  # fci builds its test here; the data passed only sets the node count
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            g, _ = F.fci(z[:, : len(NODES)], "fisherz", alpha, background_knowledge=G.knowledge(NODES)
                         if knowledge else None, show_progress=False, node_names=NODES)
    finally:
        F.CIT = factory
    return np.asarray(g.graph, dtype=np.int8)


def summarize(graphs):
    """Each adjacent pair's edge-type counts over the graphs, keyed "a|b" in node order."""
    out = {}
    n = len(NODES)
    for g in graphs:
        for i in range(n):
            for j in range(i + 1, n):
                if g[i, j] != 0:
                    out.setdefault(f"{NODES[i]}|{NODES[j]}", Counter())[edge_type(g, i, j)] += 1
    return {k: dict(v) for k, v in sorted(out.items(), key=lambda kv: (NODES.index(kv[0].split("|")[0]),
                                                                       NODES.index(kv[0].split("|")[1])))}


def job(task):
    key, algorithm, kind, mode, b = task
    z = G.STATE[key]
    start = time.time()
    g = discover(z if b < 0 else z[B.subsample(len(z), b)], algorithm, kind, mode)
    return task, g, time.time() - start


def score(out, scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts, jobs=30,
          subsamples=S.SUBSAMPLES):
    counts, names, widths, _ = G.prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts)
    return score_prepared(out, counts, names, widths, jobs, subsamples)


def score_prepared(out, counts, names, widths, jobs=30, subsamples=S.SUBSAMPLES):
    tasks = [(key, *run, b) for key in G.STATE for run in RUNS for b in range(-1, subsamples)]
    tasks.sort(key=lambda t: (t[2] != "kernel", -G.STATE[t[0]].shape[0]))  # the slow kernel FCI first
    results, seconds = {}, Counter()
    with mp.get_context("fork").Pool(jobs) as pool:
        for i, (task, g, sec) in enumerate(pool.imap_unordered(job, tasks)):
            results[task] = g
            seconds["/".join(task[1:4])] += sec
            if (i + 1) % 200 == 0:
                print(f"{i + 1} of {len(tasks)} graphs", flush=True)
    report = {"settings": {"nodes": NODES, "runs": ["/".join(r) for r in RUNS], "alpha": S.ALPHA,
                           "subsamples": subsamples, "fraction": B.FRACTION, "knots": S.KNOTS, "picks": names,
                           "widths": widths},
              "counts": counts, "cpu seconds": {k: round(v) for k, v in seconds.items()}, "graphs": {}}
    for key in G.STATE:
        for run in RUNS:
            report["graphs"][f"{key}/{'/'.join(run)}"] = {
                "n": int(G.STATE[key].shape[0]),
                "pairs": summarize([results[(key, *run, b)] for b in range(subsamples)]),
                "full sample": edges(results[(key, *run, -1)])}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


OLD = {"->": "-->", "<-": "<--", "--": "---", "<->": "<->"}  # stage 115's edge marks in this file's notation


def old_edges(entry):
    return sorted(" ".join((a, OLD[m], b)) for a, m, b in (e.split() for e in entry["full sample"]))


def replica(r, reference):
    """pc/linear/single against 115b's linear test with background knowledge: every pair's adjacency frequency and
    the full-sample edges, over every key both reports hold."""
    ref = json.loads(Path(reference).read_text())["graphs"]
    t, k = len(G.TABULAR), r["settings"]["subsamples"]
    gaps, same, keys = [], 0, 0
    for name, e in r["graphs"].items():
        if not name.endswith("/pc/linear/single"):
            continue
        old = ref.get(f"{name[: -len('/pc/linear/single')]}/linear/knowledge@{S.ALPHA}")
        if old is None:
            continue
        keys += 1
        adj = np.zeros((t + 1, t + 1))
        for pair, types in e["pairs"].items():
            a, b = (NODES.index(x) for x in pair.split("|"))
            adj[a, b] = adj[b, a] = sum(types.values()) / k
        gap = np.abs(adj[:t, :t] - np.array(old["tabular edges"])).max()
        gap = max(gap, max(abs(adj[i, t] - old["f"][v]) for i, v in enumerate(G.TABULAR)))
        gaps.append(float(gap))
        same += sorted(e["full sample"]) == old_edges(old)
    return {"keys": keys, "largest gap": round(max(gaps), 4) if gaps else None,
            "keys with a gap": int(sum(g > 1e-9 for g in gaps)), "full-sample graphs equal": same}


def read(path, summary=None, reference=None):
    r = json.loads(Path(path).read_text())
    lines = [f"== Stage 117b: complete graphs, PC and FCI ({r['settings']['subsamples']} subsamples of 80%, alpha "
             f"{r['settings']['alpha']}, background knowledge on)",
             "   subjects: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items()),
             "   cpu seconds: " + ", ".join(f"{k} {v}" for k, v in r["cpu seconds"].items())]
    if reference:
        c = replica(r, reference)
        lines.append(f"   replica (PC, linear, age as one column) against stage 115b: {c['keys']} keys, largest "
                     f"adjacency gap {c['largest gap']}, {c['keys with a gap']} keys with any gap, full-sample graphs "
                     f"equal in {c['full-sample graphs equal']}")
    for subset in G.SUBSETS:
        for run in r["settings"]["runs"]:
            lines.append(f"\n-- {subset}, {run}: full-sample edges")
            for units in G.RULED:
                for view in ("T1", "FLAIR"):
                    for kind in ("code", "twin"):
                        e = r["graphs"][f"{subset}/{units}/{kind}/{view}/{run}"]
                        lines.append(f"   {units}/{kind}/{view:5s} " + "; ".join(e["full sample"]))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name}", type=Path, required=True)
    for name in ("codes", "floors", "charts"):
        s.add_argument(f"--{name}", nargs="+", required=True)
    s.add_argument("--jobs", type=int, default=30)
    s.add_argument("--subsamples", type=int, default=S.SUBSAMPLES)
    r = sub.add_parser("read")
    r.add_argument("report", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--reference", type=Path, help="stage 115b's blocks.json, for the replica check")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse, G.named(a.codes), G.named(a.floors),
              G.named(a.charts), a.jobs, a.subsamples)
        read(a.out)
    else:
        read(a.report, a.summary, a.reference)


if __name__ == "__main__":
    sys.exit(main())
