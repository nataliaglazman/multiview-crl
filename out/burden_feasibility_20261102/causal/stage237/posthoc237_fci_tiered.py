"""Stage 237, post hoc (16 Dec; the user: "what about fci"). Exact on stage 232's matrices: tiered FCI with plasma markers as readouts (tiers 0 demographics, 1 brain,
2 plasma, 3 cognition) against tiered PC with the same tiers."""
import contextlib, io, json, sys, time
from pathlib import Path
import numpy as np
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
for d in (C / "stage237", C / "stage232", C / "stage226", C / "stage225", Path(__file__).resolve().parent):
    sys.path.insert(0, str(d))
import audit232_exact as AU, posthoc232_merged as M, score232 as S, tiered_pc as TP, tiered_fci as TF
from causallearn.graph.GraphNode import GraphNode
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
rep = json.loads((C / "stage232" / "run" / "score.json").read_text())
names, n, scores = rep["corr"]["names"], rep["subjects"], rep["scores"]
PLASMA = {"ptau217", "ab42_40", "nfl", "gfap"}
SHOW = {"age", "male", "apoe4", M.TAU, S.COG} | PLASMA
def readout(name):
    return 0 if name in S.TIER0 else 3 if name == S.COG else 2 if name in PLASMA else 1
def bk_for(nm):
    bk = BackgroundKnowledge()
    for i, name in enumerate(nm):
        bk.add_node_to_tier(GraphNode(f"X{i + 1}"), readout(name))
    bk.forbid_within_tier(0)
    return bk
END_I, END_J = {-1: "-", 1: "<", 2: "o"}, {-1: "-", 1: ">", 2: "o"}
def edges(g, nm):
    return {frozenset((nm[i], nm[j])): f"{nm[i]} {END_I[g[i, j]]}-{END_J[g[j, i]]} {nm[j]}"
            for i in range(len(nm)) for j in range(i + 1, len(nm)) if g[i, j] != 0}
t0 = time.time()
for s in ("42", "1", "2"):
    R, nm = M.merged(np.array(rep["corr"]["by_seed"][s]), names, scores)
    keep = [k for k, c in enumerate(nm) if c not in scores]; R, nm = R[np.ix_(keep, keep)], [nm[k] for k in keep]
    x = AU.exact_data(R, n); z = (x - x.mean(0)) / x.std(0); tier = [readout(c) for c in nm]
    pc_e = edges(TP.pc_tiered(z, S.ALPHA, bk_for(nm), tier).G.graph, nm)
    cap = {}
    with contextlib.redirect_stdout(io.StringIO()):
        g = TF.fci_tiered(z, S.ALPHA, bk_for(nm), tier, capture=cap)
    fas_adj = {frozenset((nm[i], nm[j])) for i, j in map(tuple, cap["fas"])}
    assert fas_adj == set(pc_e), f"seed {s}: FCI's adjacency phase differs from tiered PC's skeleton"
    fci_e = edges(g.graph, nm)
    keyset = lambda e: {k for k in e if (k & SHOW - set(S.TIER0)) and all(q in SHOW or S.S226.is_box(q) for q in k)}
    print(f"seed {s} ({time.time() - t0:.0f} s): check passes (FCI's adjacency phase = tiered PC's skeleton, "
          f"{len(pc_e)} edges); Possible-D-Sep removes {sorted(pc_e[k] for k in set(pc_e) - set(fci_e)) or 'none'}")
    for k in sorted(keyset(pc_e) | keyset(fci_e), key=lambda k: sorted(k)):
        print(f"     PC {pc_e.get(k, '(none)'):28s} FCI {fci_e.get(k, '(none)')}")
