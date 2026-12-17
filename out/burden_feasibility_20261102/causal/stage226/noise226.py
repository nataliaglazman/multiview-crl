"""Stage 226's noise and power check on a simulated stand-in (no ADNI data), run before the rules: what the planted
conditions give when the truth is known and PC's assumptions hold, at stage 225's size (730 subjects, 32 box nodes,
13 clinical nodes), and how long one PC run takes.

The stand-in is a linear Gaussian model on stage 225's own skeleton (seed 42's 73 edges, an aggregate kept on the PC):
each edge oriented by the tiers and PC's marks (cycles broken by name), each node standardized with its parents
explaining R2 .3-.6 of it, and box 224's two cognitive children (ADAS-13, FAQ) given R2 LINK each from box 224.
Boxes left out of the graph are extra nodes, each mostly its own variation plus .3 of one graph box (box 214: .35
of box 085, the age-adjacent box). Every run uses score226's own functions.

    python noise226.py OUT.json [--jobs 4] [--link 0.03] [--seed 0]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage225")]
import score226 as S  # noqa: E402

REF = HERE.parent / "stage225" / "run" / "score.json"


def dag(edges, names):
    """Stage 225's edges as parent lists: oriented edges kept unless they break the tiers, the rest (and any edge on
    a cycle) from the earlier node in a fixed order (tier, then name)."""
    order = {n: (S.tier_of(n), n) for n in names}
    parents = {n: set() for n in names}
    for a, mark, b in edges:
        if mark == "->":
            parents[b].add(a)
        elif mark == "<-":
            parents[a].add(b)
        else:
            lo, hi = sorted((a, b), key=order.get)
            parents[hi].add(lo)
    for n in names:  # tiers first: nothing points into a lower tier
        for q in list(parents[n]):
            if S.tier_of(q) > S.tier_of(n):
                parents[n].discard(q)
                parents[q].add(n)
    seen, done, topo = set(), set(), []

    def visit(n):  # depth-first; an edge closing a cycle is flipped to the fixed order
        seen.add(n)
        for q in sorted(parents[n], key=order.get):
            if q in seen and q not in done:
                parents[n].discard(q)
                parents[q].add(n)
            elif q not in done:
                visit(q)
        done.add(n)
        topo.append(n)

    for n in sorted(names, key=order.get):
        if n not in done:
            visit(n)
    return parents, topo


def world(n=730, seed=0, link=0.03):
    """The stand-in: base data (stage 225's names and order), names, and every box's node (graph and left out)."""
    ref = json.loads(REF.read_text())
    edges = ref["graphs"]["42"]["edges"]
    boxes = sorted(int(b) for b in ref["selection"]["stability"])
    names = [S.box_name(b) for b in boxes] + list(ref["clinical"]["kept"])
    parents, topo = dag(edges, names)
    rng = np.random.default_rng(seed)
    x = {}
    for v in topo:
        pa = sorted(parents[v])
        e = rng.standard_normal(n)
        if v == "male":
            x[v] = (rng.random(n) < 0.45).astype(float)
            continue
        if v == "apoe4":
            x[v] = rng.choice([0.0, 1.0, 2.0], n, p=[0.52, 0.37, 0.11])
            continue
        if not pa:
            x[v] = e
            continue
        fixed = [q for q in pa if q == "box224" and v in ("adas13", "faq")]
        free = [q for q in pa if q not in fixed]
        s = np.zeros(n)
        if free:
            w = rng.uniform(0.5, 1.0, len(free)) * rng.choice([-1, 1], len(free))
            s = S.standardize(np.column_stack([S.standardize(x[q]) for q in free]) @ w)
        r2 = rng.uniform(0.3, 0.6) if free else 0.0
        y = np.sqrt(r2) * s + np.sqrt(1 - r2 - (link if fixed else 0)) * e if free else e
        if fixed:
            y = S.standardize(y) * np.sqrt(1 - link) + np.sqrt(link) * S.standardize(x["box224"])
        x[v] = S.standardize(y)
    nodes = {b: x[S.box_name(b)] for b in boxes}
    for b in range(256):
        if b in nodes:
            continue
        src = 85 if b == S.MTL_BOX else boxes[rng.integers(len(boxes))]
        a = 0.35 if b == S.MTL_BOX else 0.3
        nodes[b] = a * nodes[src] + np.sqrt(1 - a * a) * rng.standard_normal(n)
    data = np.column_stack([x[v] for v in names])
    return data, names, nodes, boxes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--link", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    data, names, nodes, boxes = world(seed=a.seed, link=a.link)
    t = time.time()
    adj, edges = S.run_pc(data, names)
    one = time.time() - t
    left_out = [S.MTL_BOX] + [b for b in range(1, 256, 32) if b not in boxes][:7]
    t = time.time()
    rec, subs = S.run_seed(42, data, names, nodes, boxes, left_out, a.jobs,
                            repeats={"in": 1, "out": 2, "age": 8, "null": 32}, repeats_mtl=8, resamples=20)
    took = time.time() - t
    summary = S.summarise(rec)
    resample = S.resample_freq({42: subs})
    v = S.verdicts(summary, resample, [("adas13", "box224"), ("box224", "faq")])
    report = {"link": a.link, "seed": a.seed, "edges": len(edges), "box_cognition": S.S225.box_cognition(adj),
              "pc_seconds_one": one, "runs": len(rec) + len(subs), "seconds": took, "summary": summary,
              "resample": resample, "verdicts": v}
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"stand-in: {len(edges)} edges, box-cognition {report['box_cognition']}; one PC run {one:.2f} s; "
          f"{report['runs']} runs in {took:.0f} s on {a.jobs} workers")
    for row in summary["in"]:
        print(f"in  {row['strength']:.3f}: found {S.fmt_rate(row['hit'])}; other box {S.fmt_rate(row['wrong_box'])}")
    for row, m in zip(summary["out"], summary["out_mtl"]):
        print(f"out {row['strength']:.3f}: linked {S.fmt_rate(row['linked'])}; box 214 {S.fmt_rate(m['linked'])}")
    for row in summary["age"]:
        print(f"age {row['strength']:.3f}: age {S.fmt_rate(row['hit'])}; box {S.fmt_rate(row['false_box'])}")
    print(f"null: box {S.fmt_rate(summary['null']['false_box'])}; any {S.fmt_rate(summary['null']['false_any'])}")
    print("subsamples:", resample["42"]["freq"])
    print("verdicts:", json.dumps(v))


if __name__ == "__main__":
    main()
