"""Exploratory (after the control failed; not part of the rules): a targeted test of the content beyond F."""
import numpy as np, beyond_fs as B, crop_gate as G
from code_to_code import fold_list

def resid_content(problem, views):
    parts = []
    for v, y in views.items():
        y = B.standardized(y); parts.append(y - B.predict_from(problem.fs, problem.extra, y, problem.folds))
    return np.concatenate(parts, 1)

def ridge_test(y, base, R, perms=500, seed=0):
    res = B.residualizer(base)
    ry, rr = res(y[:, None])[:, 0], res(R)
    rr = B.standardized(rr)
    folds = fold_list(len(y))
    alphas = np.logspace(-1, 5, 7)
    svds = []
    for held in folds:
        fit = np.setdiff1d(np.arange(len(y)), held)
        u, s, vt = np.linalg.svd(rr[fit], full_matrices=False)
        svds.append((fit, held, u, s, vt))
    def stats(T):  # T: (n, m) targets -> (alphas, m) correlations
        out = []
        for a in alphas:
            P = np.zeros(T.shape)
            for fit, held, u, s, vt in svds:
                P[held] = rr[held] @ (vt.T @ ((s / (s**2 + a))[:, None] * (u.T @ T[fit])))
            Pc, Tc = P - P.mean(0), T - T.mean(0)
            out.append((Pc * Tc).sum(0) / np.sqrt((Pc**2).sum(0) * (Tc**2).sum(0)))
        return np.array(out)
    obs = stats(ry[:, None]).max()
    rng = np.random.default_rng(seed)
    T = np.stack([ry[rng.permutation(len(ry))] for _ in range(perms)], 1)
    null = stats(T).max(0)
    return float(obs), float((1 + (null >= obs).sum()) / (perms + 1))

problem, z = B.synthetic_problem()
pcs = np.load(B.STAGE145 / "crop_pcs.npz")
crops = {v: np.concatenate([pcs[f"{c}_{v}"] for c in ("V", "L", "T", "C")], 1) for v in B.VIEWS}
arms = [("IMG whole", B.synthetic_image()), ("IMG crops", crops)]
for s in (66, 67, 68):
    b = np.load(B.CAUSAL / B.M10.format(s), allow_pickle=True)
    arms.append((f"M10 s{s}", {"T1": b["emb_view1"], "FLAIR": b["emb_view2"]}))
for name, views in arms:
    R = resid_content(problem, views)
    out = []
    for t in B.SYN_MARKERS:
        r, p = ridge_test(problem.targets[t], problem.base(t), R, perms=1000)
        out.append(f"{t} r {r:.3f} p {p:.3f}")
    print(name, " | ".join(out), flush=True)
