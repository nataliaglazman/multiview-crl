"""Stage 117b's consensus graphs (rules in HANDOFF section 6, written 3 Dec about 23:30, before any of its results):
descriptive, from the aggregates only (stage 117b's graphs and stage 115b's blocks.json).

Per algorithm (PC, FCI), subset and representation (code or twin), over the 8 full-sample graphs: 2 picks x 2 views x
2 tests (linear with age as a spline; kernel with age as one column, which for PC is stage 115b's run):
    solid       adjacent in all 8;
    majority    in at least 3 of 4 pick-views under each test;
    one test    at least 3 of 4 under one test and at most 1 under the other;
    otherwise   inconsistent, not drawn.
An end's mark (tail '-', arrowhead '<' or '>', circle 'o') is shown when at least 75% of the graphs with the edge agree
on it; otherwise '?' (mixed).

    python consensus.py OUT.json --graphs STAGE117B_JSON --reference STAGE115B_BLOCKS_JSON [--summary TXT]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import full_graph as FG

G, NODES = FG.G, FG.NODES
TESTS = ("linear", "kernel")
SOURCES = {"pc": {"linear": ("117b", "pc/linear/spline"), "kernel": ("115b", "kernel/knowledge@0.01")},
           "fci": {"linear": ("117b", "fci/linear/spline"), "kernel": ("117b", "fci/kernel/single")}}
AGREE = 0.75
TIERS = ("solid", "majority", "one test")


def graph_edges(new, old, algorithm, test, key):
    source, suffix = SOURCES[algorithm][test]
    return FG.old_edges(old[f"{key}/{suffix}"]) if source == "115b" else new[f"{key}/{suffix}"]["full sample"]


def normalize(edge):
    """("a", "b", type) with a before b in node order."""
    a, t, b = edge.split()
    return (a, b, t) if NODES.index(a) < NODES.index(b) else (b, a, FG.flip(t))


def tier(by_test):
    c = [by_test.get(t, 0) for t in TESTS]
    if sum(c) == 8:
        return "solid"
    if min(c) >= 3:
        return "majority"
    if max(c) >= 3 and min(c) <= 1:
        return "one test"
    return "inconsistent"


def agreed(marks):
    mark, k = Counter(marks).most_common(1)[0]
    return mark if k / len(marks) >= AGREE else "?"


def consensus(new, old, algorithm, subset, kind):
    found = {}
    for test in TESTS:
        for units in G.RULED:
            for view in ("T1", "FLAIR"):
                for e in graph_edges(new, old, algorithm, test, f"{subset}/{units}/{kind}/{view}"):
                    a, b, t = normalize(e)
                    f = found.setdefault((a, b), {"by test": Counter(), "types": Counter()})
                    f["by test"][test] += 1
                    f["types"][t] += 1
    out = []
    for (a, b), f in sorted(found.items(), key=lambda kv: (NODES.index(kv[0][0]), NODES.index(kv[0][1]))):
        types = list(f["types"].elements())
        mark = f"{agreed([t[0] for t in types])}-{agreed([t[2] for t in types])}"
        out.append({"a": a, "b": b, "tier": tier(f["by test"]), "mark": mark,
                    "by test": {t: f["by test"].get(t, 0) for t in TESTS}, "types": dict(f["types"])})
    return out


def build(graphs, reference):
    report = json.loads(Path(graphs).read_text())
    new = report["graphs"]
    old = json.loads(Path(reference).read_text())["graphs"]
    return {"settings": {"nodes": NODES, "tests": list(TESTS), "agree": AGREE, "tiers": list(TIERS),
                         "counts": {s: report["counts"].get(s) for s in G.SUBSETS},
                         "sources": {a: {t: "/".join(s) for t, s in v.items()} for a, v in SOURCES.items()}},
            "consensus": {a: {s: {k: consensus(new, old, a, s, k) for k in ("code", "twin")} for s in G.SUBSETS}
                          for a in SOURCES}}


def drawn(edges):
    return {(e["a"], e["b"]): e for e in edges if e["tier"] in TIERS}


def text(c):
    lines = ["== Stage 117b: consensus graphs (descriptive; 2 picks x 2 views x 2 tests per representation)",
             "   tiers: solid = all 8 graphs; majority = 3+ of 4 under each test; one test = 3+ of 4 under one, at most "
             "1 under the other",
             "   marks: '-' tail, '<' '>' arrowhead, 'o' circle, '?' mixed (under 75% agreement)"]
    for algorithm, subsets in c["consensus"].items():
        for subset, kinds in subsets.items():
            lines.append(f"\n-- {algorithm.upper()}, {subset}")
            for kind, edges in kinds.items():
                for t in TIERS + ("inconsistent",):
                    pick = [e for e in edges if e["tier"] == t]
                    if pick:
                        lines.append(f"   {kind:4s} {t:12s} " + "; ".join(
                            f"{e['a']} {e['mark']} {e['b']} ({e['by test']['linear']}+{e['by test']['kernel']})"
                            for e in pick))
            code, twin = drawn(kinds["code"]), drawn(kinds["twin"])
            fmt = lambda d, keys: "; ".join(f"{a} {d[(a, b)]['mark']} {b}" for a, b in keys) or "-"  # noqa: E731
            lines.append("   shared:    " + fmt(code, [k for k in code if k in twin]))
            lines.append("   code only: " + fmt(code, [k for k in code if k not in twin]))
            lines.append("   twin only: " + fmt(twin, [k for k in twin if k not in code]))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--graphs", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--summary", type=Path)
    a = p.parse_args()
    c = build(a.graphs, a.reference)
    a.out.write_text(json.dumps(c, indent=1) + "\n")
    t = text(c)
    print(t)
    if a.summary:
        a.summary.write_text(t + "\n")


if __name__ == "__main__":
    sys.exit(main())
