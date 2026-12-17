"""Stage 237, post-hoc figure (16 Dec; the user: "can you show me the strength of correlations between all the nodes in
the graph"). Plain correlations among the nodes of the current graph (tau PET's two measures merged, pTau217 kept, the
ten scores as one cognition node), from stage 232's returned aggregate matrices; the PC edges (cognition as a sink,
sink_pc.py) outlined. Box nodes differ between seeds: seed 42 is shown; the other nodes are the same in every seed.
Two PNGs in run/, each with a CSV twin.

    python plot237_correlations.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = HERE.parent
for d in (HERE, C / "stage232", C / "stage226", C / "stage225"):
    sys.path.insert(0, str(d))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import audit232_exact as AU  # noqa: E402
import posthoc232_merged as M  # noqa: E402
import score232 as S  # noqa: E402
import sink_pc as SP  # noqa: E402
from causallearn.graph.GraphNode import GraphNode  # noqa: E402
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge  # noqa: E402

SEED = "42"
INK, INK2 = "#191919", "#666666"
CMAP = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#ec4647"])
LABEL = {"age": "age", "male": "sex (male)", "apoe4": "APOE4", "ab42_40": "Aβ42/40", "ptau217": "pTau217",
         M.TAU: "tau PET", "nfl": "NfL", "gfap": "GFAP", "box224": "box 224", S.COG: "cognition"}
SHOWN = ["age", "male", "apoe4", "ab42_40", "ptau217", M.TAU, "nfl", "gfap", "box224", S.COG]

rep = json.loads((C / "stage232" / "run" / "score.json").read_text())
names, n, scores = rep["corr"]["names"], rep["subjects"], rep["scores"]
R, nm = M.merged(np.array(rep["corr"]["by_seed"][SEED]), names, scores)
keep = [k for k, c in enumerate(nm) if c not in scores]
R, nm = R[np.ix_(keep, keep)], [nm[k] for k in keep]

bk = BackgroundKnowledge()
for i, name in enumerate(nm):
    bk.add_node_to_tier(GraphNode(f"X{i + 1}"), S.tier_of(name))
bk.forbid_within_tier(0)
x = AU.exact_data(R, n)
g = SP.pc_sinks((x - x.mean(0)) / x.std(0), S.ALPHA, bk, [nm.index(S.COG)]).G.graph
EDGES = {frozenset((nm[i], nm[j])) for i in range(len(nm)) for j in range(i + 1, len(nm)) if g[i, j] or g[j, i]}


def heatmap(order, out, annotate, title, size):
    idx = [nm.index(c) for c in order]
    A = R[np.ix_(idx, idx)]
    lab = [LABEL.get(c, c.replace("box", "box ")) for c in order]
    fig, ax = plt.subplots(figsize=size, dpi=150)
    im = ax.imshow(A, cmap=CMAP, vmin=-1, vmax=1)
    for i in range(len(order)):
        for j in range(len(order)):
            if i != j and frozenset((order[i], order[j])) in EDGES:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6 if annotate else 0.9))
            if annotate and i != j:
                ax.text(j, i, f"{A[i, j]:+.2f}".replace("+0", "+").replace("-0", "−"), ha="center", va="center",
                        fontsize=8, color=INK if abs(A[i, j]) < 0.6 else "white")
    ax.set_xticks(range(len(order)), lab, rotation=90 if not annotate else 45, ha="center" if not annotate else "right",
                  fontsize=8 if annotate else 6)
    ax.set_yticks(range(len(order)), lab, fontsize=8 if annotate else 6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("correlation", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(title, fontsize=11, weight="bold", loc="left")
    fig.text(0.01, 0.005, f"Plain correlations, {n} subjects (A1), from stage 232's returned matrix; box nodes are seed "
             f"{SEED}'s codes, the other nodes are the same in every seed.\nBlack outline: an edge in the current PC graph "
             "(Fisher z, α .01, cognition as a sink). A correlation without an outline was explained by other nodes.",
             fontsize=7, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(HERE / "run" / out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with open(HERE / "run" / out.replace(".png", ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node"] + order)
        for c, row in zip(order, A):
            w.writerow([c] + [f"{v:.4f}" for v in row])


heatmap(SHOWN, "correlations_graph_nodes.png", True, "Correlations between the nodes of the current graph", (8.2, 7))
boxes = sorted((c for c in nm if S.S226.is_box(c)), key=lambda c: int(c[3:]))
order = ["age", "male", "apoe4", "ab42_40", "ptau217", M.TAU, "nfl", "gfap"] + boxes + [S.COG]
assert sorted(order) == sorted(nm)
heatmap(order, "correlations_all_nodes.png", False, f"All {len(order)} nodes of the graph", (9.5, 8.6))
print("figures written;", len(EDGES), "edges")
