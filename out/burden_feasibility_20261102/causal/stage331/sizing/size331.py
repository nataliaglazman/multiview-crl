"""Sizing of stage 331 on made-up people: what the true measures, equal codes, better codes and a useless code score, and how often each rule fires."""
import sys, time, warnings
from multiprocessing import Pool
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/nataliaglazman/Desktop/PhD/projects/multiview-crl")
from eval.causal.tabular_scm import simulate_tabular
import pcfast

NODES = ["total grey", "ventricle", "lesion", "hippocampus", "entorhinal thick", "thalamus", "sup frontal area"]
R = np.eye(7)
for (i, j), v in {(0,1):-.45,(0,2):-.35,(0,3):.55,(0,4):.4,(0,5):.5,(0,6):.5,(1,2):.4,(1,3):-.5,(1,4):-.35,(1,5):-.35,(1,6):-.25,(2,3):-.25,(2,4):-.15,(2,5):-.25,(2,6):-.15,
                  (3,4):.5,(3,5):.4,(3,6):.2,(4,5):.2,(4,6):.05,(5,6):.25}.items(): R[i, j] = R[j, i] = v
READ = {"con": [.55,.82,.65,.45,.20,.43,.15], "ae": [.55,.82,.58,.38,.17,.37,.15], "reg": [.60,.83,.63,.55,.27,.50,.25],
        "con1": [.45,.80,.54,.38,.17,.36,.12], "ae1": [.42,.78,.38,.30,.14,.30,.10]}
N, HELD = 982, 272

def sigma_for(target):
    """noise added to each measure so that the best linear read of measure k from the code has the wanted R2"""
    s = 1 / np.array(target) - 1
    for _ in range(4000):
        cov = R + np.diag(s); r2 = np.einsum("ij,ij->i", R @ np.linalg.inv(cov), R)
        s = np.clip(s * np.exp(.5 * (r2 - np.array(target)) * 4), 1e-3, 1e4)
    return np.sqrt(s), r2

SIG = {k: sigma_for(v)[0] for k, v in READ.items()}

def reads(code, m):
    out = np.empty_like(m); fold = np.arange(len(m)) % 5
    for f in range(5):
        tr, te = fold != f, fold == f
        a = np.column_stack([np.ones(tr.sum()), code[tr]]); b = np.linalg.solve(a.T @ a + 1e-3 * np.eye(a.shape[1]), a.T @ m[tr])
        out[te] = np.column_stack([np.ones(te.sum()), code[te]]) @ b
    return out

def scores(links, truth, w=7):
    """links (..., p, p), truth (S, p, p) -> {group: F1 (..., S)}, plus pooled counts"""
    p = truth.shape[-1]; iu = np.triu_indices(p, 1); im = np.arange(p) < w
    a, b = im[iu[0]], im[iu[1]]
    l, t = links[..., iu[0], iu[1]], truth[:, iu[0], iu[1]]
    out = {}
    for g, k in (("brain-table", a ^ b), ("known", ~(a & b)), ("table", ~a & ~b)):
        tp, fp, fn = (l & t)[..., k].sum(-1), (l & ~t)[..., k].sum(-1), (~l & t)[..., k].sum(-1)
        out[g] = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        out[g + " tp"], out[g + " fp"] = tp, fp
    return out

def moments(w, x, z):
    """weights (K, n), reads (n, 7), tables (S, n, 5) -> covariances (K, S, 12, 12)"""
    K, S = len(w), len(z); n = w.sum(1)
    zz = z.transpose(1, 0, 2).reshape(len(x), -1)
    mx, mz = w @ x / n[:, None], (w @ zz / n[:, None]).reshape(K, S, 5)
    xx = np.einsum("kn,ni,nj->kij", w, x, x, optimize=True) / n[:, None, None] - mx[:, :, None] * mx[:, None]
    xz = np.array([(x * v[:, None]).T @ zz for v in w]).reshape(K, 7, S, 5) / n[:, None, None, None] - mx[:, :, None, None] * mz[:, None]
    tt = np.array([[w[k] @ (z[s][:, :, None] * z[s][:, None]).reshape(len(x), -1) for s in range(S)] for k in range(0)]) if False else np.stack([(w @ (z[s][:, :, None] * z[s][:, None]).reshape(len(x), -1)) for s in range(S)], 1).reshape(K, S, 5, 5) / n[:, None, None, None] - mz[..., None] * mz[:, :, None]
    c = np.empty((K, S, 12, 12)); c[:, :, :7, :7] = xx[:, None]; c[:, :, :7, 7:] = xz.transpose(0, 2, 1, 3); c[:, :, 7:, :7] = xz.transpose(0, 2, 3, 1); c[:, :, 7:, 7:] = tt
    return c

def world(job):
    seed, codes, S, K, part, noise_dims, shared = job
    rng = np.random.default_rng([331, seed])
    m = rng.multivariate_normal(np.zeros(7), R, size=N); m = (m - m.mean(0)) / m.std(0)
    held = np.arange(N) >= N - HELD
    e_all = rng.normal(size=(N, 7))
    arms = {}
    for name in codes:
        kind = name.split("|")[0]
        e_mod = rng.normal(size=(N, 7))
        for t in range(3):
            e = np.sqrt(shared[0]) * e_all + np.sqrt(shared[1]) * e_mod + np.sqrt(1 - sum(shared)) * rng.normal(size=(N, 7))
            code = np.column_stack([m + e * SIG[kind], rng.normal(size=(N, noise_dims))])
            arms[f"{name}|{t}"] = reads(code, m)[held]
    first = next(iter(arms.values()))
    arms["true"] = m[held]
    code = np.column_stack([m, rng.normal(size=(N, noise_dims))])[rng.permutation(N)]
    arms["useless"] = reads(code, m)[held]
    sims = [simulate_tabular(m, seed=1000 * seed + s) for s in range(S)]
    z = np.array([np.column_stack([q.covariates, q.discovery_treatment, q.discovery_outcome])[held] for q in sims])
    truth = np.array([q.adjacency for q in sims], bool)
    take = int(round(part * HELD))
    w = np.ones((K + 1, HELD)); 
    for k in range(1, K + 1):
        w[k] = 0; w[k, rng.permutation(HELD)[:take]] = 1
    out = {}
    for a, x in arms.items():
        c = moments(w, x, z)
        l = np.concatenate([pcfast.skeletons(c[:1], HELD), pcfast.skeletons(c[1:], take)]) if K else pcfast.skeletons(c[:1], HELD)
        s = scores(l, truth)
        out[a] = {g: v.mean(-1) for g, v in s.items()}
        out[a]["r2"] = 1 - ((x - m[held]) ** 2).mean(0) / m[held].var(0)
        out[a]["each"] = {g: s[g][0] for g in ("brain-table", "known")}
    return out

def run(codes, worlds, S=100, K=100, part=.8, noise_dims=20, shared=(.4, .2), procs=10):
    with Pool(procs) as pool:
        return pool.map(world, [(s, codes, S, K, part, noise_dims, shared) for s in range(worlds)], chunksize=1)
