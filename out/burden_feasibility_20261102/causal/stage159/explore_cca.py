import numpy as np, beyond_fs as B, crop_gate as G
from code_to_code import fold_list
problem, z = B.synthetic_problem()
names = list(G.NAMES)
burden = B.standardized(z)[:, names.index("burden")]
own = B.standardized(burden - B.predict_from(problem.fs, problem.extra, burden, problem.folds))
pcs = np.load(B.STAGE145 / "crop_pcs.npz")
def cf_r2(x, y):
    p = np.zeros(len(y))
    for held in fold_list(len(y)):
        fit = np.setdiff1d(np.arange(len(y)), held)
        X = np.column_stack([np.ones(len(fit)), x[fit]]); b = np.linalg.lstsq(X, y[fit], rcond=None)[0]
        p[held] = np.column_stack([np.ones(len(held)), x[held]]) @ b
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def inv_sqrt(c):
    w, v = np.linalg.eigh(c); return (v / np.sqrt(w)) @ v.T
def cca_scores(a, b, k, reg):
    a = a - a.mean(0); b = b - b.mean(0); n = len(a)
    caa = a.T @ a / n; cbb = b.T @ b / n; cab = a.T @ b / n
    caa += reg * np.trace(caa) / len(caa) * np.eye(len(caa)); cbb += reg * np.trace(cbb) / len(cbb) * np.eye(len(cbb))
    wa, wb = inv_sqrt(caa), inv_sqrt(cbb)
    u, s, vt = np.linalg.svd(wa @ cab @ wb)
    return (a @ wa @ u[:, :k] + b @ wb @ vt[:k].T) / 2, s[:k]
for c in ("L", "V", "T", "C"):
    res = {}
    for v in B.VIEWS:
        y = B.standardized(pcs[f"{c}_{v}"]); res[v] = y - B.predict_from(problem.fs, problem.extra, y, problem.folds)
    out = []
    for reg in (0.1, 0.5):
        sc, s = cca_scores(res["T1"], res["FLAIR"], 5, reg)
        out.append(f"reg {reg}: own R2 {cf_r2(sc, own):.3f} (canon corr {np.round(s[:3],2)}) test p "
                   f"{B.linear_test(problem.targets['m_burden'], problem.base('m_burden'), sc, 1000)['p']:.3f}")
    print(c, " | ".join(out), flush=True)
