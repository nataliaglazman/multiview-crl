"""Stage 237, post hoc (16 Dec, after the results; not a rule; the user: "stop conditioning on the sink nodes"
and "decide on whether tau pet and pta217 are both needed"). Checks of sink_pc.py on stage 232's returned correlation matrices (exact rows; aggregates only), then the graphs
for the tau-marker options under the sink rule. Prototype; nothing here is a stage result."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
for d in (C / "stage232", C / "stage226", C / "stage225", Path(__file__).resolve().parent):
    sys.path.insert(0, str(d))
import audit232_exact as AU  # noqa: E402
import posthoc232_merged as M  # noqa: E402
import score232 as S  # noqa: E402
import sink_pc as SP  # noqa: E402
from causallearn.graph.GraphNode import GraphNode  # noqa: E402
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge  # noqa: E402

rep = json.loads((C / "stage232" / "run" / "score.json").read_text())
names, n, scores = rep["corr"]["names"], rep["subjects"], rep["scores"]
TAU, PT, COG = M.TAU, "ptau217", S.COG
SHOW = {"age", "male", "apoe4", "ptau217", "ab42_40", "nfl", "gfap", TAU, COG, "tau_all"}


def bk_for(nm):
    bk = BackgroundKnowledge()
    for i, name in enumerate(nm):
        bk.add_node_to_tier(GraphNode(f"X{i + 1}"), S.tier_of(name))
    bk.forbid_within_tier(0)
    return bk


def edges(g, nm):
    out = {}
    for i in range(len(nm)):
        for j in range(i + 1, len(nm)):
            if g[i, j] != 0 or g[j, i] != 0:
                mark = "->" if (g[i, j] == -1 and g[j, i] == 1) else "<-" if (g[i, j] == 1 and g[j, i] == -1) else "--"
                out[frozenset((nm[i], nm[j]))] = (nm[i], mark, nm[j])
    return out


def sub(R, nm, keep_names):
    idx = [nm.index(c) for c in keep_names]
    return R[np.ix_(idx, idx)], list(keep_names)


def add_tau_all(R, nm):
    """All three tau measures as one node: the standardized sum of merged tau PET and pTau217 (at tau PET's place)."""
    i, j = nm.index(TAU), nm.index(PT)
    t = (R[i] + R[j]) / math.sqrt(2 + 2 * R[i, j])
    R2 = R.copy()
    R2[i, :] = R2[:, i] = t
    R2[i, i] = 1.0
    nm2 = ["tau_all" if c == TAU else c for c in nm]
    keep = [c for c in nm2 if c != PT]
    return sub(R2, nm2, keep)


ROWS = {}


def run(R, nm, sinks_by_name=(), stock=False):
    key = (tuple(nm), R.tobytes())
    if key not in ROWS:
        ROWS[key] = AU.exact_data(R, n)  # one set of exact rows per matrix, shared by stock and sink runs
    x = ROWS[key]
    if stock:
        _, _, cg = S.run_pc_t(x, nm)
    else:
        cg = SP.pc_sinks((x - x.mean(0)) / x.std(0), S.ALPHA, bk_for(nm), [nm.index(c) for c in sinks_by_name])
    return cg


t0 = time.time()
report = {}
for s in ("42", "1", "2"):
    R, nm = M.merged(np.array(rep["corr"]["by_seed"][s]), names, scores)
    base = [c for c in nm if c not in scores]
    Rb, nb = sub(R, nm, base)
    up = [c for c in base if c != COG]
    Ru, nu = sub(R, nm, up)
    # T1: no sinks = stock PC, graph and separating sets
    a, b = run(Rb, nb, stock=True), run(Rb, nb)
    assert (a.G.graph == b.G.graph).all(), f"seed {s}: no-sink graph differs from stock PC"
    assert all((a.sepset[i, j] is None) == (b.sepset[i, j] is None) and
               (a.sepset[i, j] is None or sorted(map(sorted, a.sepset[i, j])) == sorted(map(sorted, b.sepset[i, j])))
               for i in range(len(nb)) for j in range(len(nb))), f"seed {s}: separating sets differ"
    # T2: cognition as a sink = stock PC on the upstream nodes for every upstream edge and mark; cognition's parents
    c = run(Rb, nb, [COG])
    u = run(Ru, nu, stock=True)
    ec, eu = edges(c.G.graph, nb), edges(u.G.graph, nu)
    ec_up = {k: v for k, v in ec.items() if COG not in k}
    assert set(ec_up) == set(eu), f"seed {s}: upstream adjacency differs: {set(ec_up) ^ set(eu)}"
    assert nu == [x for x in nb if x != COG]
    marks = [k for k in eu if ec_up[k] != eu[k]]
    assert not marks, f"seed {s}: upstream marks differ: {[(ec_up[k], eu[k]) for k in marks]}"
    assert all(COG not in [nb[q] for t in (c.sepset[i, j] or []) for q in t]
               for i in range(len(nb)) for j in range(len(nb))), "a separating set holds the sink"
    stock_par = sorted(x for k in edges(a.G.graph, nb) if COG in k for x in k if x != COG)
    sink_par = sorted(x for k in ec if COG in k for x in k if x != COG)
    print(f"seed {s}: T1 no-sink = stock PC (graph, separating sets); T2 sink rule = stock PC on the upstream nodes "
          f"({len(eu)} edges, every mark); cognition's neighbours: stock {stock_par}, sink rule {sink_par}  "
          f"({time.time() - t0:.0f} s)", flush=True)
    # the options under the sink rule
    options = {"both": (Rb, nb), "tau PET only": sub(Rb, nb, [x for x in nb if x != PT]),
               "pTau217 only": sub(Rb, nb, [x for x in nb if x != TAU]), "all three as one": add_tau_all(Rb, nb)}
    report[s] = {}
    for name, (Ro, no) in options.items():
        g = run(Ro, no, [COG]).G.graph
        e = edges(g, no)
        keep = sorted(" ".join(v) for k, v in e.items() if all(x in SHOW or S.S226.is_box(x) for x in k)
                      and (k & SHOW - {"age", "male", "apoe4"}))
        report[s][name] = keep
    print(f"seed {s}: options done ({time.time() - t0:.0f} s)", flush=True)
out = Path(__file__).resolve().parent / "run" / "posthoc237_sink_options.json"
out.write_text(json.dumps(report, indent=1))
print("CHECKS PASS; options in", out)
