"""Stage 237, post hoc (16 Dec; the user: "is there anything we can do about the ptau/tau pet problem"). Exact on stage 232's matrices: (1) tiered_pc with the current tiers equals sink_pc with cognition as a
sink; (2) the graph with plasma markers as readouts: tiers 0 demographics, 1 brain (boxes, tau PET), 2 plasma
(pTau217, Abeta42/40, NfL, GFAP), 3 cognition."""
import json, math, sys
from pathlib import Path
import numpy as np
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
for d in (C / "stage237", C / "stage232", C / "stage226", C / "stage225", Path(__file__).resolve().parent):
    sys.path.insert(0, str(d))
import audit232_exact as AU, posthoc232_merged as M, score232 as S, sink_pc as SP, tiered_pc as TP
from causallearn.graph.GraphNode import GraphNode
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
rep = json.loads((C / "stage232" / "run" / "score.json").read_text())
names, n, scores = rep["corr"]["names"], rep["subjects"], rep["scores"]
PLASMA = {"ptau217", "ab42_40", "nfl", "gfap"}
SHOW = {"age", "male", "apoe4", M.TAU, S.COG} | PLASMA
def current(name): return S.tier_of(name)
def readout(name):
    if name in S.TIER0: return 0
    if name == S.COG: return 3
    return 2 if name in PLASMA else 1
def bk_for(nm, tier_fn):
    bk = BackgroundKnowledge()
    for i, name in enumerate(nm):
        bk.add_node_to_tier(GraphNode(f"X{i + 1}"), tier_fn(name))
    bk.forbid_within_tier(0)
    return bk
def edges(g, nm):
    out = {}
    for i in range(len(nm)):
        for j in range(i + 1, len(nm)):
            if g[i, j] or g[j, i]:
                m = "->" if (g[i, j] == -1 and g[j, i] == 1) else "<-" if (g[i, j] == 1 and g[j, i] == -1) else "--"
                out[frozenset((nm[i], nm[j]))] = f"{nm[i]} {m} {nm[j]}"
    return out
def pr(R, nm, x, y, cond):
    idx = [nm.index(x), nm.index(y)] + [nm.index(c) for c in cond]
    P = np.linalg.inv(R[np.ix_(idx, idx)]); r = -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])
    z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(n - len(cond) - 3); return r, math.erfc(abs(z) / math.sqrt(2))
res = {}
for s in ("42", "1", "2"):
    R, nm = M.merged(np.array(rep["corr"]["by_seed"][s]), names, scores)
    keep = [k for k, c in enumerate(nm) if c not in scores]; R, nm = R[np.ix_(keep, keep)], [nm[k] for k in keep]
    x = AU.exact_data(R, n); z = (x - x.mean(0)) / x.std(0)
    a = SP.pc_sinks(z, S.ALPHA, bk_for(nm, current), [nm.index(S.COG)])
    b = TP.pc_tiered(z, S.ALPHA, bk_for(nm, current), [current(c) for c in nm])
    assert (a.G.graph == b.G.graph).all(), f"seed {s}: tiered PC with the current tiers differs from the sink rule"
    c = TP.pc_tiered(z, S.ALPHA, bk_for(nm, readout), [readout(q) for q in nm])
    e_old, e_new = edges(a.G.graph, nm), edges(c.G.graph, nm)
    shown = lambda e: [v for k, v in sorted(e.items(), key=lambda kv: kv[1]) if (k & SHOW - set(S.TIER0)) and all(q in SHOW or S.S226.is_box(q) for q in k)]
    raw = c.sepset[nm.index("box224"), nm.index(M.TAU)]
    sep = "adjacent" if raw is None else [sorted(nm[q] for q in t) for t in raw]
    res[s] = shown(e_new)
    print(f"seed {s}: check passes (tiered PC, current tiers = sink rule). With plasma as readouts: {len(e_new)} edges "
          f"({len(e_old)} before); changed: +{sorted(e_new[k] for k in set(e_new) - set(e_old))} "
          f"-{sorted(e_old[k] for k in set(e_old) - set(e_new))}\n   box 224 - tau PET: {sep}; partial r given tier 0 "
          f"{pr(R, nm, 'box224', M.TAU, list(S.TIER0))[0]:+.3f}")
    for v in res[s]: print("     ", v)
