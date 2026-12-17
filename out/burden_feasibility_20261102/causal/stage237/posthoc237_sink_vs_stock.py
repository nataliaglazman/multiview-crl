"""Stage 237, post hoc (16 Dec). How many edges the sink rule changes against stage 232's merged composite graph (stock PC, cognition conditioned
on), full sample, exact. Prototype check."""
import json, sys
from pathlib import Path
import numpy as np
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
for d in (C / "stage232", C / "stage226", C / "stage225", Path(__file__).resolve().parent):
    sys.path.insert(0, str(d))
import audit232_exact as AU, posthoc232_merged as M, score232 as S, sink_pc as SP
from causallearn.graph.GraphNode import GraphNode
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
rep = json.loads((C / "stage232" / "run" / "score.json").read_text())
names, n, scores = rep["corr"]["names"], rep["subjects"], rep["scores"]
def bk_for(nm):
    bk = BackgroundKnowledge()
    for i, name in enumerate(nm):
        bk.add_node_to_tier(GraphNode(f"X{i + 1}"), S.tier_of(name))
    bk.forbid_within_tier(0)
    return bk
def adj(g, nm):
    return {frozenset((nm[i], nm[j])) for i in range(len(nm)) for j in range(i + 1, len(nm)) if g[i, j] or g[j, i]}
for s in ("42", "1", "2"):
    R, nm = M.merged(np.array(rep["corr"]["by_seed"][s]), names, scores)
    keep = [k for k, c in enumerate(nm) if c not in scores]
    Rb, nb = R[np.ix_(keep, keep)], [nm[k] for k in keep]
    x = AU.exact_data(Rb, n)
    stock = adj(S.run_pc_t(x, nb)[2].G.graph, nb)
    sink = adj(SP.pc_sinks((x - x.mean(0)) / x.std(0), S.ALPHA, bk_for(nb), [nb.index(S.COG)]).G.graph, nb)
    kind = lambda e: "+".join(sorted("box" if S.S226.is_box(v) else "tier0" if v in S.TIER0 else "cognition" if v == S.COG else "biomarker" for v in e))
    print(f"seed {s}: {len(stock)} edges stock, {len(sink)} with the sink rule; only with the sink rule: "
          f"{sorted(' - '.join(sorted(e)) + ' (' + kind(e) + ')' for e in sink - stock)}; only stock: "
          f"{sorted(' - '.join(sorted(e)) + ' (' + kind(e) + ')' for e in stock - sink)}")
