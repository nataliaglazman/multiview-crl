"""How much of each whitened code direction does the rest of the code NOT predict (cross-fitted kernel ridge,
crop_gate's GRID and folds)? Stage 153 keeps a candidate only if a crop reads this unique part at R2 >= .10, so a
code whose directions are near-functions of each other leaves little for any crop to read.

Families: the stage 149 ceilings (a) factors, (b) factors + 3 noise columns rotated (seed 149), a curve ceiling (d):
factors + 3 smooth functions of them, rotated the same way; M10 10-unit codes; stage 97's 7- and 8-unit charts."""

import sys

import numpy as np
from joblib import Parallel, delayed
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

D = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal"
GRID = {"alpha": [1e-3, 1e-2, 1e-1, 1.0], "gamma": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
M10 = D + "/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100_s{}.npz"
CHART = D + "/stage97/bundles/c{}_s{}.npz"
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]


def standardized(x):
    x = np.asarray(x, np.float64)
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 0, sd, 1.0)


def whiten(z, variance=1e-9):
    z = np.asarray(z, np.float64)
    z = z - z.mean(0)
    vals, vecs = np.linalg.eigh(np.cov(z, rowvar=False))
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    keep = vals >= variance * vals.sum()
    return z @ vecs[:, keep] / np.sqrt(vals[keep])


def unique_share(zw, j, seed=0):
    t = standardized(zw[:, j:j + 1])[:, 0]
    given = standardized(np.delete(zw, j, axis=1))
    folds = KFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), given, t, cv=folds)
    return float(np.mean((t - pred) ** 2))


def codes():
    b66 = np.load(M10.format(66), allow_pickle=True)
    z = np.asarray(b66["z_content"], np.float64)
    rng = np.random.default_rng(149)
    wide = np.column_stack([standardized(z), rng.standard_normal((len(z), 3))])
    q = np.linalg.qr(rng.standard_normal((10, 10)))[0]
    s = standardized(z)
    br, ve, th, lr = s[:, 0], s[:, 1], s[:, 3], s[:, 5]
    curves = standardized(np.column_stack([br ** 2, br * lr, np.tanh(ve + th)]))
    out = {"ceiling (a) 7 factors": z, "ceiling (b) +3 noise, rotated": wide @ q,
           "ceiling (d) +3 curves, rotated": np.column_stack([s, curves]) @ q}
    for seed, views in ((66, ("emb_view1", "emb_view2")), (67, ("emb_view1",))):
        b = np.load(M10.format(seed), allow_pickle=True)
        assert np.allclose(np.asarray(b["z_content"], np.float64), z, atol=1e-3)
        for v in views:
            out[f"M10 s{seed} {v}"] = b[v]
    for width in (7, 8):
        b = np.load(CHART.format(width, 66), allow_pickle=True)
        assert np.allclose(np.asarray(b["z_content"], np.float64), z, atol=1e-3)
        for v in ("emb_view1", "emb_view2"):
            out[f"chart {width}u s66 {v}"] = b[v]
    return out


def main():
    jobs = []
    whitened = {}
    for name, code in codes().items():
        zw = whiten(code)
        whitened[name] = zw
        jobs += [(name, j) for j in range(zw.shape[1])]
    res = Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 4)(
        delayed(unique_share)(whitened[n], j) for n, j in jobs)
    by = {}
    for (n, j), r in zip(jobs, res):
        by.setdefault(n, []).append(r)
    print("unique share = 1 - R2 of a whitened direction from the code's other directions (kernel ridge, 5-fold)")
    for n, v in by.items():
        v = np.array(v)
        print(f"{n:34s} dims {len(v):2d}  median {np.median(v):.2f}  min {v.min():.2f}  "
              f"below .10: {int((v < .10).sum())}  all: {' '.join(f'{x:.2f}' for x in sorted(v))}")


if __name__ == "__main__":
    main()
