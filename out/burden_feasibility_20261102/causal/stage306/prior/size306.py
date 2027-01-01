"""Sizing for the wider-autoencoder rules: what principal-components codes hold and what bias they leave, by width; and can the scoring cope with many columns? No training."""
import sys, json, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
H = Path(__file__).resolve().parent; sys.path[:0] = ["/private/tmp/claude-502/s/794991359170/scratchpad/work/rules/width", "/private/tmp/claude-502/s/794991359170/scratchpad/work/rules/sim/codes/stage96"]
import width304 as U, width304b as B
P = {k: v for k, v in np.load(H / "pca306_codes.npz").items() if k != "report"}; KS = (10, 16, 32, 64, 128, 256); REF = ("contrastive", 10, 66)
def part(code): d = np.load(U.file_of(*code), allow_pickle=True); return np.asarray(d["emb_view1"], float), np.asarray(d["emb_view2"], float), np.asarray(d["z_own"], float), np.asarray(d["z_content"], float)
def block(name, how):
    kind, k = name.split(":"); a, b, _, z = part(REF); sel = lambda x, y: {"T1": x, "FLAIR": y, "both": np.column_stack((x, y))}[how]
    if kind in ("ae", "co"): m = {"ae": "autoencoder", "co": "contrastive"}[kind]; w, s = map(int, k.split("s")); return sel(*part((m, w, s))[:2])
    pc = sel(P["t1"][:, :int(k)], P["flair"][:, :int(k)]).astype(float)
    return pc if kind == "pc" else np.column_stack((sel(a, b), pc)) if kind == "co+pc" else np.column_stack((z, pc))
def read(name, how):
    import nonlinear_complete as NC, own_directions as O
    from sklearn.kernel_ridge import KernelRidge; from sklearn.linear_model import RidgeCV; from sklearn.model_selection import GridSearchCV, cross_val_predict
    x, own = O.standardized(block(name, how)), O.standardized(part(REF)[2]); r2 = lambda p: (1 - np.mean((own - p) ** 2, 0) / own.var(0)).round(3).tolist()
    return name, how, r2(cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), NC.GRID, cv=3), x, own, cv=O.FOLDS)), r2(cross_val_predict(RidgeCV(alphas=np.logspace(-3, 4, 15)), x, own, cv=O.FOLDS))
def effect(name, how, kind):
    _, z, _, adj, own, _ = U.load(REF); B.learner(kind); e = B.errors(z, adj, own, block(name, how), range(10), [np.arange(len(z))]); return name, how, kind, float(np.mean(e)), float(np.sqrt(np.mean(np.square(e))))
if __name__ == "__main__":
    t = time.time(); pc = [f"pc:{k}" for k in KS]
    if sys.argv[1] == "read":
        jobs = [(n, h) for n in pc for h in U.HOW] + [(f"co+pc:{k}", "both") for k in KS[2:]] + [("co:10s66", "both"), ("ae:16s76", "both")]
        res = Parallel(n_jobs=5)(delayed(read)(*j) for j in sorted(jobs, key=lambda j: -int(j[0].split(":")[1].split("s")[0]))); F = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
        print(" " * 18, "  ".join(f"{f:>13s}" for f in F), "  (own part: kernel / linear reader)")
        for n, h, k, l in sorted(res, key=lambda r: (r[0].split(":")[0], U.HOW.index(r[1]), int(r[0].split(":")[1].split("s")[0]))): print(f"{n:11s} {h:6s}", "  ".join(f"{a:6.2f}/{b:6.2f}" for a, b in zip(k, l)))
    else:
        jobs = [(n, "both", k) for n in (*pc, *(f"true+pc:{k}" for k in KS[2:]), "co:10s66", "co:10s67", "ae:10s66", "ae:10s67", "ae:16s76", "ae:16s77") for k in ("fixed", "tuned")] + [(n, h, "fixed") for n in pc for h in ("T1", "FLAIR")]
        res = Parallel(n_jobs=4)(delayed(effect)(*j) for j in sorted(jobs, key=lambda j: -int(j[0].split(":")[1].split("s")[0])))
        for r in sorted(res, key=lambda r: (r[0].split(":")[0], r[1], r[2], int(r[0].split(":")[1].split("s")[0]))): print(f"{r[0]:12s} {r[1]:6s} {r[2]:6s} bias {r[3]:+.3f}  RMSE {r[4]:.3f}")
    json.dump(res, open(H / f"size_{sys.argv[1]}.json", "w")); print(f"{time.time()-t:.0f} s")
