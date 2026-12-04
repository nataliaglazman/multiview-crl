"""Stage 118's comparison (rules in HANDOFF section 6, written 4 Dec about 00:30, before any of its results), from the
aggregate reports of its three jobs: the references (16 and 20 units), 64 units and 256 units.

Consensus per group, algorithm, subset and representation, over the group's codes x 2 views x 2 tests (linear with age
as a spline; kernel with age as one column): solid in every graph; majority at least 75% under each test; one test at
least 75% under one and at most 25% under the other; otherwise inconsistent. An end's mark is shown at 75% agreement.
Rule W1 (kernel test given age as a spline and sex, all subjects, p < .01 in at least two thirds of a group's
code-views): a width keeps the narrow codes' marker information if, for p-tau217 and NfL, its code relates and its twin
does not. Rule W2: the code's consensus image neighbours (solid or majority) per algorithm against the references'.

Described (listed in the rules; this code added after the references' and 64-unit reports were read): part B per
marker, test and condition (code-views with p < .01; mean share of subsamples rejecting), and how often each node links
to the image over the 50 subsamples, also for stage 117b's charts from their aggregates (PC's kernel graphs are stage
115b's, as in consensus.py) and their part B (stage 117's age_check.json).

    python compare.py OUT.json --reports GROUP=JSON ... [--charts STAGE117_CONSENSUS_JSON]
        [--chart-graphs STAGE117B_JSON --chart-blocks STAGE115B_BLOCKS_JSON] [--chart-markers STAGE117_JSON]
        [--summary TXT]
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import full_graph as FG

NODES = FG.NODES
GROUPS = ("refs", "c64", "c256")
TESTS = ("linear", "kernel")
RUNS = {"pc": {"linear": "pc/linear/spline", "kernel": "pc/kernel/single"},
        "fci": {"linear": "fci/linear/spline", "kernel": "fci/kernel/single"}}
SUBSETS = ("all", "heldout")
DRAWN = ("solid", "majority")
MARKERS = ("ptau217", "nfl", "gfap")
PLASMA = ("ptau217", "ab42_40", "nfl", "gfap")
AGREE, MAJORITY, MINORITY = 0.75, 0.75, 0.25
VIEWS, CONDITIONS, ALPHA = ("T1", "FLAIR"), ("marginal", "age_sex"), 0.01


def normalize(edge):
    a, t, b = edge.split()
    return (a, b, t) if NODES.index(a) < NODES.index(b) else (b, a, FG.flip(t))


def tier(share):
    if all(share[t] == 1 for t in TESTS):
        return "solid"
    if all(share[t] >= MAJORITY for t in TESTS):
        return "majority"
    if max(share.values()) >= MAJORITY and min(share.values()) <= MINORITY:
        return "one test"
    return "inconsistent"


def agreed(marks):
    mark, k = Counter(marks).most_common(1)[0]
    return mark if k / len(marks) >= AGREE else "?"


def consensus(report, algorithm, subset, kind):
    labels = report["settings"]["labels"]
    per_test = 2 * len(labels)
    found = {}
    for test in TESTS:
        for label in labels:
            for view in ("T1", "FLAIR"):
                for e in report["graphs"][f"{subset}/{label}/{kind}/{view}/{RUNS[algorithm][test]}"]["full sample"]:
                    a, b, t = normalize(e)
                    f = found.setdefault((a, b), {"by test": Counter(), "types": Counter()})
                    f["by test"][test] += 1
                    f["types"][t] += 1
    out = []
    for (a, b), f in sorted(found.items(), key=lambda kv: (NODES.index(kv[0][0]), NODES.index(kv[0][1]))):
        types = list(f["types"].elements())
        out.append({"a": a, "b": b, "tier": tier({t: f["by test"].get(t, 0) / per_test for t in TESTS}),
                    "mark": f"{agreed([t[0] for t in types])}-{agreed([t[2] for t in types])}",
                    "by test": {t: f["by test"].get(t, 0) for t in TESTS}, "of": per_test, "types": dict(f["types"])})
    return out


def neighbours(edges):
    return sorted({e["b"] if e["a"] == "image" else e["a"] for e in edges
                   if e["tier"] in DRAWN and "image" in (e["a"], e["b"])}, key=NODES.index)


def w1(report):
    labels = report["settings"]["labels"]
    need = math.ceil(2 / 3 * 2 * len(labels))
    out = {}
    for m in MARKERS:
        hits = {k: sum(report["B"][f"all/{label}/{k}/{view}/kernel"][m]["age_sex"]["p"] < 0.01 for label in labels
                       for view in ("T1", "FLAIR")) for k in ("code", "twin")}
        out[m] = {"code": hits["code"], "twin": hits["twin"], "of": 2 * len(labels), "need": need,
                  "code relates": hits["code"] >= need, "twin relates": hits["twin"] >= need}
    out["keeps"] = all(out[m]["code relates"] and not out[m]["twin relates"] for m in ("ptau217", "nfl"))
    return out


def w2(cons, group, algorithm):
    mine = set(neighbours(cons[group][algorithm]["all"]["code"]))
    refs = set(neighbours(cons["refs"][algorithm]["all"]["code"]))
    verdict = []
    if (mine - refs) & set(PLASMA):
        verdict.append("adds markers: " + ", ".join(sorted((mine - refs) & set(PLASMA), key=NODES.index)))
    if (mine - refs) - set(PLASMA):
        verdict.append("adds: " + ", ".join(sorted((mine - refs) - set(PLASMA), key=NODES.index)))
    if refs - mine:
        verdict.append("loses: " + ", ".join(sorted(refs - mine, key=NODES.index)))
    return {"neighbours": sorted(mine, key=NODES.index), "references": sorted(refs, key=NODES.index),
            "verdict": "; ".join(verdict) or "the same"}


def shares(get, labels):
    """Per node and test, the share of subsamples with an edge at the image, averaged over labels x views; get(label,
    view, test) gives one code-view's shares by node."""
    out = {}
    for n in NODES[:-1]:
        out[n] = {t: round(sum(get(lab, v, t).get(n, 0) for lab in labels for v in VIEWS) / (2 * len(labels)), 3)
                  for t in TESTS}
    return out


def image_share(report, algorithm, subset, kind):
    b = report["settings"]["subsamples"]

    def get(label, view, test):
        pairs = report["graphs"][f"{subset}/{label}/{kind}/{view}/{RUNS[algorithm][test]}"]["pairs"]
        return {n: sum(pairs.get(f"{n}|image", {}).values()) / b for n in NODES[:-1]}

    return shares(get, report["settings"]["labels"])


def chart_share(graphs, blocks, algorithm, subset, kind):
    """image_share for stage 117b's charts; PC's kernel graphs are stage 115b's (its per-node frequency "f")."""
    b = graphs["settings"]["subsamples"]

    def get(units, view, test):
        key = f"{subset}/{units}/{kind}/{view}"
        if algorithm == "pc" and test == "kernel":
            return blocks["graphs"][f"{key}/kernel/knowledge@0.01"]["f"]
        pairs = graphs["graphs"][f"{key}/{RUNS[algorithm][test]}"]["pairs"]
        return {n: sum(pairs.get(f"{n}|image", {}).values()) / b for n in NODES[:-1]}

    return shares(get, list(graphs["settings"]["picks"]))


def part_b(report, subset):
    """Per test, marker and condition: code-views (and twin-views) with p < .01, and the mean share of subsamples
    rejecting."""
    labels = report["settings"]["labels"]
    out = {}
    for test in TESTS:
        for m in report["settings"]["markers"]:
            for c in CONDITIONS:
                for k in ("code", "twin"):
                    e = [report["B"][f"{subset}/{label}/{k}/{view}/{test}"][m][c] for label in labels for view in VIEWS]
                    out.setdefault(test, {}).setdefault(m, {}).setdefault(c, {})[k] = {
                        "hits": sum(x["p"] < ALPHA for x in e), "of": len(e),
                        "subsamples": round(sum(x["rejected"] for x in e) / len(e), 3)}
    return out


def build(reports, chart_sources=None, chart_markers=None):
    r = {g: json.loads(Path(p).read_text()) for g, p in reports.items()}
    cons = {g: {a: {s: {k: consensus(r[g], a, s, k) for k in ("code", "twin")} for s in SUBSETS} for a in RUNS}
            for g in r}
    rules = {"W1": {g: w1(r[g]) for g in r},
             "W2": {g: {a: w2(cons, g, a) for a in RUNS} for g in r if g != "refs" and "refs" in r}}
    share = {g: {a: {s: {k: image_share(r[g], a, s, k) for k in ("code", "twin")} for s in SUBSETS} for a in RUNS}
             for g in r}
    if chart_sources:
        graphs, blocks = (json.loads(Path(p).read_text()) for p in chart_sources)
        share = {"charts": {a: {s: {k: chart_share(graphs, blocks, a, s, k) for k in ("code", "twin")} for s in SUBSETS}
                            for a in RUNS}, **share}
    markers = {g: {s: part_b(r[g], s) for s in SUBSETS} for g in r}
    if chart_markers:
        m = json.loads(Path(chart_markers).read_text())
        old = {"settings": {"labels": list(m["settings"]["picks"]), "markers": m["settings"]["markers"]}, "B": m["B"]}
        markers = {"charts": {s: part_b(old, s) for s in SUBSETS}, **markers}
    return {"settings": {"nodes": NODES, "groups": {g: r[g]["settings"]["labels"] for g in r}, "tests": list(TESTS),
                         "counts": next(iter(r.values()))["counts"], "agree": AGREE,
                         "tiers": ["solid", "majority", "one test"]},
            "directions": {g: r[g]["directions"] for g in r}, "consensus": cons, "rules": rules,
            "described": {"image share": share, "part B": markers}}


def text(c, charts=None):
    lines = ["== Stage 118: wide ADNI codes against the 16- and 20-unit references, top 14 shared directions",
             "   consensus tiers: solid = every graph; majority = 75%+ under each test; one test = 75%+ under one, 25% "
             "or less under the other; marks '-' tail, '<' '>' arrowhead, 'o' circle, '?' mixed"]
    for g, kinds in c["directions"].items():
        keep = {k: [d[k]["would keep"] for d in kinds.values()] for k in ("code", "twin")}
        lines.append(f"   {g}: shared directions the keep test would keep, of 14: code {keep['code']}, twin "
                     f"{keep['twin']}")
    lines.append("\n-- Rule W1: markers beyond age and sex (kernel, all subjects; code-views with p < .01)")
    for g, w in c["rules"]["W1"].items():
        lines.append(f"   {g:5s} " + "; ".join(f"{m} code {w[m]['code']}/{w[m]['of']}, twin {w[m]['twin']}/{w[m]['of']}"
                                             for m in MARKERS)
                     + f" (need {w['ptau217']['need']}) -> {'keeps' if w['keeps'] else 'does not keep'}")
    lines.append("\n-- Rule W2: the code's consensus image neighbours (solid or majority), all subjects")
    for g, algos in c["rules"]["W2"].items():
        for a, w in algos.items():
            lines.append(f"   {g:5s} {a.upper():3s} {', '.join(w['neighbours']) or '-'} against references "
                         f"{', '.join(w['references']) or '-'}: {w['verdict']}")
    if charts:
        ch = json.loads(Path(charts).read_text())["consensus"]
        for a in RUNS:
            nb = neighbours(ch[a]["all"]["code"])
            lines.append(f"   charts (stage 117b) {a.upper()}: {', '.join(nb) or '-'}")
    lines.append("\n-- Described: part B, code-views with p < .01, marginal / given age (spline) and sex: code vs twin")
    for g, subsets in c["described"]["part B"].items():
        for s, tests in subsets.items():
            for test, markers in tests.items():
                of = next(iter(markers.values()))["marginal"]["code"]["of"]
                lines.append(f"   {g:6s} {s:7s} {test:6s} (of {of}): " + "; ".join(
                    f"{m} {e['marginal']['code']['hits']}/{e['age_sex']['code']['hits']} vs "
                    f"{e['marginal']['twin']['hits']}/{e['age_sex']['twin']['hits']}" for m, e in markers.items()))
    lines.append("\n-- Described: share of the subsamples with an edge at the image (mean over code-views), linear | kernel;"
                 " nodes at .05 or more")
    for g, algos in c["described"]["image share"].items():
        for a, subsets in algos.items():
            for s, kinds in subsets.items():
                for k, sh in kinds.items():
                    lines.append(f"   {g:6s} {a.upper():3s} {s:7s} {k}: " + "  ".join(
                        f"{n} {v['linear']:.2f}|{v['kernel']:.2f}" for n, v in sh.items() if max(v.values()) >= 0.05))
    for g in c["consensus"]:
        for a in RUNS:
            for s in SUBSETS:
                lines.append(f"\n-- {g}, {a.upper()}, {s}")
                for k in ("code", "twin"):
                    for t in ("solid", "majority", "one test", "inconsistent"):
                        pick = [e for e in c["consensus"][g][a][s][k] if e["tier"] == t]
                        if pick:
                            lines.append(f"   {k:4s} {t:12s} " + "; ".join(
                                f"{e['a']} {e['mark']} {e['b']} ({e['by test']['linear']}+{e['by test']['kernel']}"
                                f"/{e['of']})" for e in pick))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--reports", nargs="+", required=True)
    p.add_argument("--charts", type=Path)
    p.add_argument("--chart-graphs", type=Path)
    p.add_argument("--chart-blocks", type=Path)
    p.add_argument("--chart-markers", type=Path)
    p.add_argument("--summary", type=Path)
    a = p.parse_args()
    reports = dict(x.split("=", 1) for x in a.reports)
    if (a.chart_graphs is None) != (a.chart_blocks is None):
        raise SystemExit("--chart-graphs and --chart-blocks go together")
    c = build({g: reports[g] for g in GROUPS if g in reports},
              (a.chart_graphs, a.chart_blocks) if a.chart_graphs else None, a.chart_markers)
    a.out.write_text(json.dumps(c, indent=1) + "\n")
    t = text(c, a.charts)
    print(t)
    if a.summary:
        a.summary.write_text(t + "\n")


if __name__ == "__main__":
    sys.exit(main())
