"""Stage 229 audit (16 Dec, desktop session b2b16421, after the results): PC on APOE4, age and the six biomarkers, exactly: Fisher-z PC depends only on the correlation matrix and n, so a
dataset built to have stage 229's correlation matrix (B.corr, n = 303) reproduces PC's tests on these 8 variables."""
import json, math, sys
import numpy as np
from itertools import combinations
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'stage225'))
import score225 as S225

d = json.load(open(HERE / 'run' / 'score.json'))
B = d['b']
names = ['apoe4', 'age'] + B['biomarkers']
k = len(names); n = B['subjects']
R = np.eye(k)
for key, v in B['corr'].items():
    a, b = key.split(' ')
    i, j = names.index(a), names.index(b)
    R[i, j] = R[j, i] = v['r']
rng = np.random.default_rng(0)
U = rng.standard_normal((n, k)); U -= U.mean(0)
Q, _ = np.linalg.qr(U); Q *= math.sqrt(n)
X = Q @ np.linalg.cholesky(R).T
assert np.allclose(np.corrcoef(X.T), R, atol=1e-12)

def p_of(x, y, S):
    idx = [names.index(x), names.index(y)] + [names.index(s) for s in S]
    P = np.linalg.inv(R[np.ix_(idx, idx)])
    r = -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])
    z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(n - len(S) - 3)
    return r, math.erfc(abs(z) / math.sqrt(2))

for x, y, S in [('gfap', 'tau_meta_temporal', ['tau_entorhinal']), ('gfap', 'tau_meta_temporal', ['ptau217']),
                ('gfap', 'tau_meta_temporal', ['ptau217', 'tau_entorhinal']),
                ('nfl', 'tau_meta_temporal', ['tau_entorhinal']), ('nfl', 'tau_meta_temporal', ['gfap', 'tau_entorhinal']),
                ('nfl', 'tau_meta_temporal', ['ptau217']),
                ('age', 'gfap', ['nfl']), ('age', 'tau_entorhinal', []), ('ptau217', 'tau_entorhinal', ['tau_meta_temporal']),
                ('ptau217', 'tau_entorhinal', ['ab42_40', 'gfap', 'tau_meta_temporal']),
                ('ptau217', 'tau_meta_temporal', ['tau_entorhinal']),
                ('ptau217', 'tau_meta_temporal', ['ab42_40', 'gfap', 'tau_entorhinal'])]:
    r, p = p_of(x, y, S)
    print(f"{x} _|_ {y} | {S}: partial r {r:+.3f}, p {p:.4f} -> {'independent' if p > 0.01 else 'dependent'}")

from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
nodes = [GraphNode(f"X{i + 1}") for i in range(k)]
bk = BackgroundKnowledge()
for node, name in zip(nodes, names):
    bk.add_node_to_tier(node, S225.tier_of(name))
bk.forbid_within_tier(0)
cg = pc(X, 0.01, 'fisherz', stable=True, background_knowledge=bk, show_progress=False)
g = cg.G.graph
print('PC on these 8 alone (no boxes, no scores, no sex):')
for i in range(k):
    for j in range(i + 1, k):
        if g[i, j] != 0 or g[j, i] != 0:
            m = '->' if (g[i, j] == -1 and g[j, i] == 1) else '<-' if (g[i, j] == 1 and g[j, i] == -1) else '--'
            print('  ', names[i], m, names[j])
for i in range(k):
    for j in range(i + 1, k):
        if g[i, j] == 0 and g[j, i] == 0:
            print('   sep', names[i], names[j], [sorted(names[t] for t in s) for s in (cg.sepset[i, j] or [])])
