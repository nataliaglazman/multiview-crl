"""Stage 237, post hoc (16 Dec; the user: "what about fci"). Exact on stage 232's matrices: causal-learn 0.1.4.8's FCI (Fisher z, alpha .01, the current tiers as
background knowledge) on the current graph's nodes, against PC with cognition as a sink (sink_pc.py)."""
import contextlib, io, json, sys, time
from pathlib import Path
import numpy as np
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
for d in (C / "stage237", C / "stage232", C / "stage226", C / "stage225"):
    sys.path.insert(0, str(d))
import audit232_exact as AU, posthoc232_merged as M, score232 as S, sink_pc as SP
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
rep = json.loads((C / "stage232" / "run" / "score.json").read_text())
names, n, scores = rep["corr"]["names"], rep["subjects"], rep["scores"]
SHOW = {"age", "male", "apoe4", "ptau217", "ab42_40", "nfl", "gfap", M.TAU, S.COG}
def bk_for(nm):
    bk = BackgroundKnowledge()
    for i, name in enumerate(nm):
        bk.add_node_to_tier(GraphNode(f"X{i + 1}"), S.tier_of(name))
    bk.forbid_within_tier(0)
    return bk
END_I, END_J = {-1: "-", 1: "<", 2: "o"}, {-1: "-", 1: ">", 2: "o"}
def edges(g, nm):
    return {frozenset((nm[i], nm[j])): f"{nm[i]} {END_I[g[i, j]]}-{END_J[g[j, i]]} {nm[j]}".replace("--- ", "-- ")
            for i in range(len(nm)) for j in range(i + 1, len(nm)) if g[i, j] != 0}
t0 = time.time()
for s in ("42", "1", "2"):
    R, nm = M.merged(np.array(rep["corr"]["by_seed"][s]), names, scores)
    keep = [k for k, c in enumerate(nm) if c not in scores]; R, nm = R[np.ix_(keep, keep)], [nm[k] for k in keep]
    x = AU.exact_data(R, n); z = (x - x.mean(0)) / x.std(0)
    pc_e = edges(SP.pc_sinks(z, S.ALPHA, bk_for(nm), [nm.index(S.COG)]).G.graph, nm)
    with contextlib.redirect_stdout(io.StringIO()):  # causal-learn prints orientation steps even when not verbose
        g, _ = fci(z, "fisherz", S.ALPHA, background_knowledge=bk_for(nm), show_progress=False, verbose=False)
    fci_e = edges(g.graph, nm)
    keyset = lambda e: {k for k in e if (k & SHOW - set(S.TIER0)) and all(q in SHOW or S.S226.is_box(q) for q in k)}
    print(f"seed {s} ({time.time() - t0:.0f} s): PC {len(pc_e)} edges, FCI {len(fci_e)}; FCI adds "
          f"{sorted(fci_e[k] for k in set(fci_e) - set(pc_e)) or 'none'}; FCI drops "
          f"{sorted(pc_e[k] for k in set(pc_e) - set(fci_e)) or 'none'}")
    for k in sorted(keyset(pc_e) | keyset(fci_e), key=lambda k: sorted(k)):
        print(f"     PC {pc_e.get(k, '(none)'):28s} FCI {fci_e.get(k, '(none)')}")
    for a, b in (("box224", M.TAU), ("box224", "ptau217")):
        k = frozenset((a, b)); print(f"     {a} - {b}: PC {'edge' if k in pc_e else 'no edge'}, FCI {'edge' if k in fci_e else 'no edge'}")
