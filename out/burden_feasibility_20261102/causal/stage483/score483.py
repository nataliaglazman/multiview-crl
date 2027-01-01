"""Frozen-encoder agreement, stage 483. Only the report and direction summaries leave the job."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import scipy.linalg as la

DIMS = (8, 16, 32, 64, 128, 256)
SIZES = (32, 64, 128, 218, 300)
GAMMAS = (.03, .1, .3, 1., 3.)
NETS = ("original", "agnostic")
VIEWS = ("T1", "FLAIR")
METHODS = ("linear", "gaussian")
PATHS = ("stage333", "stage476")
TAGS = ("", "aimpairs476F_")
TEMPLATE = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def data(root):
    ids = np.load(root / "stage384/ids.npy").astype(str)
    with np.load(root / "stage418u/local/people.npz") as f:
        rows, held = f["rows"], f["held"]
    tr, test = rows[~held], rows[held]
    require(len(set(ids)) == len(ids) == 1552 and len(set(rows)) == 982, "ID counts")
    require(len(tr) == 710 and len(test) == 272 and tr.min() >= 0 and tr.max() < 1121
            and test.min() >= 1121 and test.max() < 1552, "partition")
    codes = {}
    for name, folder, tag in zip(NETS, PATHS, TAGS):
        with np.load(root / folder / "exports" / TEMPLATE.format(tag)) as f:
            parts = ("train", "val", "test")
            who = [f["ids_" + s].astype(str) for s in parts]
            require(len(who[0]) == 1121 and np.array_equal(np.concatenate(who), ids), "IDs")
            code = np.concatenate([f["code_" + s] for s in parts], axis=1).astype(float)
            require(code.shape == (2, 1552, 512) and np.isfinite(code).all(), "shape or values")
            codes[name] = code
    folds = [np.flatnonzero(np.isin(test, rows[k])) for k in
             np.array_split(np.random.default_rng(141).permutation(len(rows)), 5)]
    require(np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(test))), "folds")
    return codes, tr, test, folds


def standard(z, fit):
    scale = z[fit].std(0)
    require(np.min(scale) > 1e-10, "constant input")
    return (z - z[fit].mean(0)) / scale, scale


def fit_kernel(k, cross, y):
    """Ridge with unpenalised intercept. Return predictions, per-output LOO MSE and penalty indices."""
    col = k.mean(0)
    k = k - col - col[:, None] + col.mean()
    cross = cross - col - cross.mean(1, keepdims=True) + col.mean()
    eig, u = la.eigh(k, driver="evd", check_finite=False)
    eig = np.maximum(eig, 0.)
    grid = eig[-1] * np.logspace(-7, 1, 25)
    require(grid[0] > 0, "constant kernel")
    mu = y.mean(0)
    target = y - mu
    uy, squared = u.T @ target, u * u
    errors = []
    for lam in grid:
        shrink = eig / (eig + lam)
        denom = 1 - 1 / len(y) - squared @ shrink
        residual = (target - u @ (uy * shrink[:, None])) / denom[:, None]
        errors.append(np.mean(residual**2, axis=0))
    choice = np.argmin(errors, axis=0)
    pred = mu + (cross @ u) @ (uy / (eig[:, None] + grid[choice]))
    return pred, np.min(errors, axis=0), choice


def predict(x, y, a):
    """All arguments have already been transformed on fitting rows only."""
    k, q = x @ x.T, a @ x.T
    lin, _, il = fit_kernel(k, q, y)
    diag = k.diagonal()
    d = np.maximum(diag[:, None] + diag - 2*k, 0)
    t = np.maximum((a*a).sum(1)[:, None] + diag - 2*q, 0)
    scale = d.mean()
    best = np.inf
    for gamma in GAMMAS:
        r, err, idx = fit_kernel(np.exp(-gamma*d/scale), np.exp(-gamma*t/scale), y)
        if err.sum() < best:
            best, gau, ig, win = err.sum(), r, idx, gamma
    return (lin, gau), (win, float(np.mean(il == 0)), float(np.mean(il == 24)),
                        float(np.mean(ig == 0)), float(np.mean(ig == 24)))


def metrics(y, preds, full, sd=None):
    """Columns: reference SS, linear and nonlinear SSE, full SS and equal-weight SS/SSE."""
    cols = [y, *(y - p for p in preds)]
    equal = cols if sd is None else [z / sd for z in cols]
    return np.stack([(c*c).sum(1) for c in (*cols, full, *equal)], axis=1)


def paired(z, tr, other, out):
    import align474 as align

    fit_codes = [standard(v, tr)[0] for v in z]
    step = align.Step(fit_codes, tr, other)
    # Correlations are computed before orthogonalisation, as in stage 476.
    scores = [x[out] @ a for x, a in zip(fit_codes, step.scores)]
    r = np.mean(standard(scores[0], np.arange(len(out)))[0] *
                standard(scores[1], np.arange(len(out)))[0], axis=0)
    return step.scores, r


def projections(y, preds, a, scale):
    """Project into the space used for the paired directions, centred within the test fold for variance."""
    truth, *diff = y, y - preds[0], y - preds[1]
    a = a * scale[:, None]
    centered = truth - truth.mean(0)
    unit = a / la.norm(a, axis=0)
    q = la.qr(unit, mode="economic")[0]
    totals = np.full(y.shape[1], np.sum(centered**2))
    table = [totals]
    for basis in (unit, q):
        table.extend(np.sum((x @ basis)**2, axis=0) for x in (centered, truth, *diff))
    return np.stack(table, axis=1)


def schedules(tr, people, out, fold):
    other = np.setdiff1d(people, out)
    pool = np.setdiff1d(np.arange(1121, 1552), out)
    require(len(pool) > 300 and np.isin(other, pool).all(), "bad pool")
    yield "old", other
    yield "full", pool
    yield "seen710", tr
    yield "seen1121", np.arange(1121)
    for rep in range(5):
        order = np.random.default_rng([483, fold, rep]).permutation(pool)
        for n in SIZES:
            yield str(n), order[:n]


def worker(z, tr, people, idx, fold):
    out = people[idx]
    other = np.setdiff1d(people, out)
    dirs, corr = paired(z, tr, other, out)
    rows, params, axes, direct = {}, {}, [], []
    for key, fit in schedules(tr, people, out, fold):
        require(len(np.intersect1d(fit, out)) == 0 and len(np.unique(fit)) == len(fit), "overlap")
        new = [standard(v, fit) for v in z]
        both = [p[0] for p in new]
        if key == "full":
            bases = [la.svd(v[fit], full_matrices=False, lapack_driver="gesvd")[2][:max(DIMS)].T
                     for v in both]
        for target in (0, 1):
            x, y = both[1-target], both[target]
            xf, yf, xt, yt = x[fit], y[fit], x[out], y[out]

            def record(label, trainx, trainy, testx, testy, sd=None):
                predictions, info = predict(trainx, trainy, testx)
                rows.setdefault((label, target), []).append(metrics(testy, predictions, yt, sd))
                params.setdefault((label, target), []).append(info)
                return predictions

            pred = record(key, xf, yf, xt, yt)
            if key != "full":
                continue
            ratio = new[target][1] / z[target][tr].std(0)
            axes.append(projections(yt, pred, dirs[target], ratio))
            direct.append(np.stack([np.sum(yt**2, 1), np.sum((yt-xt)**2, 1),
                                    np.sum(yt*xt, 1)/(la.norm(yt, axis=1)*la.norm(xt, axis=1))], axis=1))
            perm = np.random.default_rng([483, fold, target, 999]).permutation(len(fit))
            record("shuffle", xf, yf[perm], xt, yt)
            bx, by = bases[1-target], bases[target]
            fx, fy, tx, ty = xf @ bx, yf @ by, xt @ bx, yt @ by
            for k in DIMS:
                s = np.s_[:, :k]
                std = fy[s].std(0)
                record(f"both{k}", fx[s], fy[s], tx[s], ty[s], std)
                # Fit each target cutoff separately so the nonlinear bandwidth is chosen for that cutoff.
                record(f"target{k}", xf, fy[s], xt, ty[s], std)
    return (idx, {key: np.mean(val, 0) for key, val in rows.items()},
            {key: np.asarray(val) for key, val in params.items()}, corr, axes, direct)


def table_summary(runs, weights):
    idx = np.concatenate([f[0] for f in runs])
    order = np.argsort(idx)
    rows, draws = {}, {}
    for key in sorted({k[0] for k in runs[0][1]}):
        details, boot = {}, []
        for target in (0, 1):
            keyv = key, target
            stacked = np.concatenate([run[1][keyv] for run in runs])[order]
            allparams = np.concatenate([run[2][keyv] for run in runs])
            ss, l, g, total, eq, el, eg = (weights @ stacked).T
            keep = ss / total
            samples = dict(linear=1-l/ss, gaussian=1-g/ss, kept=keep,
                           full_linear=(ss-l)/total, full_gaussian=(ss-g)/total,
                           equal_linear=1-el/eq, equal_gaussian=1-eg/eq)
            boot.append(samples)
            details[VIEWS[target]] = {k: float(v[0]) for k, v in samples.items()} | {
                "gamma": allparams[:, 0].tolist(), "penalty_edges": allparams[:, 1:].mean(0).tolist()}
        draws[key] = {k: (boot[0][k]+boot[1][k])/2 for k in boot[0]}
        rows[key] = details | {"mean": {k: interval(v) for k, v in draws[key].items()}}
    return rows, draws


def interval(a):
    return [float(a[0]), *np.percentile(a[1:], [2.5, 97.5]).tolist()]


def axes_summary(runs):
    r = np.mean([f[3] for f in runs], 0)
    count = np.maximum(r, 0)**2
    axes = np.sum([f[4] for f in runs], axis=0)
    columns = dict(rank=np.arange(1,len(r)+1), correlation=r, cumulative_score=np.cumsum(count))
    for v, label in enumerate(VIEWS):
        total, var, ss, lin, gau, unique, base, l, g = axes[v].T
        require(np.isclose(unique.sum(), total[0]), "orthogonal shares")
        columns.update({label+"_"+k: val for k, val in dict(
            variance_share=var/total, linear=1-lin/ss, gaussian=1-gau/ss,
            extra_share=unique/total, cumulative_share=np.cumsum(unique/total),
            cumulative_linear=np.cumsum(base-l)/base.sum(),
            cumulative_gaussian=np.cumsum(base-g)/base.sum()).items()})
    return columns, {"sum": float(count.sum()), "above_half": int((r>.5).sum())}


def comparisons(draws):
    d = draws
    def gap(key, method="linear"):
        return d["original"][key][method] - d["agnostic"][key][method]
    compare = {}
    for label, start, end in [("more_people", gap("218"), gap("full")),
                              ("nonlinear", gap("full"), gap("full", "gaussian")),
                              ("retain64", gap("full"), gap("both64")),
                              ("both_changes", gap("218"), gap("full", "gaussian"))]:
        delta = interval(start-end)
        half = interval(.5*start-end)
        compare[label] = dict(before=interval(start), after=interval(end),
                              narrowing=delta, over_half=half, majority=bool(half[1]>0),
                              verdict="narrower" if delta[1]>0 else "wider" if delta[2]<0 else "uncertain")
    for model, x in d.items():
        compare[model] = dict(nonlinear_gain=interval(x["full"]["gaussian"]-x["full"]["linear"]),
                              size_gain=interval(x["full"]["linear"]-x["218"]["linear"]),
                              pca_gain=interval(x["both64"]["linear"]-x["full"]["linear"]),
                              old_nonlinear_gain=interval(x["old"]["gaussian"]-x["old"]["linear"]))
    return compare


def summarize(results, codes, tr, people, folds, dest, verify=True):
    dest.mkdir(exist_ok=True, parents=True)
    n = len(people)
    weights = np.vstack([np.ones(n), np.random.default_rng(483).multinomial(n, np.ones(n)/n, 2000)])
    sizes = [n-len(i) for i in folds]
    report = {"old_n": sizes, "max_n": [s+159 for s in sizes]}
    draws, tables = {}, {}
    for j, name in enumerate(NETS):
        runs = results[j*len(folds):(j+1)*len(folds)]
        table, draws[name] = table_summary(runs, weights)
        tables[name], shared = axes_summary(runs)
        z = codes[name][:, people]
        std = (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True)
        corr = (std[0]*std[1]).mean(0)
        d = np.concatenate([f[5] for f in runs], axis=1).sum(1)
        direct = dict(cosine=float(d[0,2]/n), r2=float(np.mean(1-d[:,1]/d[:,0])),
                      coordinate_mean=float(corr.mean()), coordinate_median=float(np.median(corr)))
        old = table["old"]["mean"]["linear"][0]
        if verify:
            require(abs(old - (.599, .231)[j]) < .002, name+" old R2")
            require(abs(shared["sum"] - (83.7,165.8)[j]) < 1, name+" sum")
            require(max(table["shuffle"][v][m] for v in VIEWS for m in METHODS) < .03, "shuffle")
        for view in VIEWS:
            ax = tables[name]
            for method in METHODS:
                require(abs(ax[view+"_cumulative_"+method][-1]-table["full"][view][method]) < 1e-9,
                        "projection reconstruction")
        report[name] = dict(scores=table, paired=shared, direct=direct)
    report["contrasts"] = comparisons(draws)
    for name, columns in tables.items():
        require(all(np.isfinite(a).all() for a in columns.values()), "nonfinite direction")
        with (dest / (name+"_directions.csv")).open("w") as f:
            w = csv.writer(f)
            w.writerow(columns.keys())
            w.writerows(zip(*columns.values()))
    (dest / "results.json").write_text(json.dumps(report, indent=1, allow_nan=False)+"\n")


def main():
    from joblib import Parallel, delayed
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    codes, tr, people, folds = data(args.root)
    print("paired exports and partitions checked", flush=True)
    results = Parallel(n_jobs=args.jobs, verbose=5, max_nbytes=None)(
        delayed(worker)(codes[m], tr, people, idx, i) for m in NETS for i, idx in enumerate(folds))
    summarize(results, codes, tr, people, folds, args.dest)
    print("agreement, directions, energy, shuffled pairs checked", flush=True)


if __name__ == "__main__":
    main()
