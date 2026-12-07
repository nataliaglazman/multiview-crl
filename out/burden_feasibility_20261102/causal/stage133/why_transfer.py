"""Stage 133 (rules in HANDOFF section 6, written 5 Dec about 10:49, before this code ran): why stage 123's synthetic
autoencoder disadvantage does not transfer to ADNI. The user asked "Can you think of why ...", then "Run some tests if
you need".

    python why_transfer.py synthetic OUT.json --bank DIR --style NPZ --bundles LABEL=NPZ ... [--train 1000]
        A1: the R2 of each view's gain, bias and noise from its image (20 in-brain intensity quantiles and 32 principal
        components), raw and z-scored inside the brain. A2: each bundle's cross-view R2, and the images'.
    python why_transfer.py adni OUT.json --codes LABEL=EXPORT ... --floors LABEL=EXPORT ... --charts DIR ... --bank DIR
        B1: cross-view R2 of every loaded representation (fitted on training subjects, read on held-out ones).
    python why_transfer.py control OUT.json --anchors CSV --tables DEMOGRAPHICS APOE --manifest CSV --codes ... \\
        --floors ... --charts ... [--bank DIR] [--seeds 20] [--jobs 8]
        B2: stage 112b's benchmark (unchanged; pinned copies beside this file) with leave-one-anchor-out sets and the
        20-unit code with its anchors' linear directions projected out.
    python why_transfer.py rules DIR [--summary TXT]
"""

import argparse
import json
from pathlib import Path

import numpy as np

QUANTILES = np.linspace(0.05, 0.95, 20)
COMPONENTS = 32
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0)
REMOVES, KEEPS = 0.10, 0.50  # rule Z (KEEPS: raw R2 needed; REMOVES: z-scored R2 allowed)
STAYS = 0.30
SHARED, BEYOND, SAME = 0.70, 0.20, 0.10  # rule V
SEES, BLIND = 0.10, 0.05  # rule P


# --- cross-view R2 ---------------------------------------------------------------------------------------------------

def standardize(fit, *others):
    m, s = fit.mean(0), fit.std(0)
    s[s < 1e-12] = 1.0
    return [(x - m) / s for x in (fit, *others)]


def kernel_r2(x_fit, y_fit, x_eval, y_eval):
    """rbf kernel ridge from x to every column of y (standardized on the fitting rows; gamma by the median heuristic,
    alpha by 3-fold search); the R2 averaged over y's columns on the evaluation rows."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GridSearchCV

    x_fit, x_eval = standardize(x_fit, x_eval)
    y_fit, y_eval = standardize(y_fit, y_eval)
    d = ((x_fit[:, None, :] - x_fit[None, :, :]) ** 2).sum(-1)
    gamma = 1.0 / np.median(d[np.triu_indices(len(x_fit), 1)])
    search = GridSearchCV(KernelRidge(kernel="rbf", gamma=gamma), {"alpha": list(ALPHAS)}, cv=3, scoring="r2")
    search.fit(x_fit, y_fit)
    return float(r2_score(y_eval, search.predict(x_eval), multioutput="uniform_average"))


def linear_r2(x_fit, y_fit, x_eval, y_eval):
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score

    x_fit, x_eval = standardize(x_fit, x_eval)
    y_fit, y_eval = standardize(y_fit, y_eval)
    model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(x_fit, y_fit)
    return float(r2_score(y_eval, model.predict(x_eval), multioutput="uniform_average"))


def cross_view(v1_fit, v2_fit, v1_eval, v2_eval):
    """One view's representation predicted from the other's, both directions averaged; kernel and linear."""
    out = {}
    for name, f in (("kernel", kernel_r2), ("linear", linear_r2)):
        out[name] = round((f(v2_fit, v1_fit, v2_eval, v1_eval) + f(v1_fit, v2_fit, v1_eval, v2_eval)) / 2, 4)
    return out


def cross_view_cv(v1, v2, folds=5, seed=0):
    """cross_view averaged over folds of one set of subjects."""
    order = np.random.default_rng(seed).permutation(len(v1))
    parts = np.array_split(order, folds)
    rs = []
    for k in range(folds):
        test = parts[k]
        fit = np.concatenate([parts[j] for j in range(folds) if j != k])
        rs.append(cross_view(v1[fit], v2[fit], v1[test], v2[test]))
    return {name: round(float(np.mean([r[name] for r in rs])), 4) for name in rs[0]}


# --- part A: the synthetic bank ----------------------------------------------------------------------------------------

def zscore_in_brain(x):
    """Each scan z-scored over its non-zero voxels; the background stays 0."""
    x = x.astype(np.float32).reshape(len(x), -1).copy()
    for i in range(len(x)):
        m = x[i] != 0
        v = x[i, m]
        x[i, m] = (v - v.mean()) / (v.std() + 1e-8)
    return x


def summaries(train, test, zscored):
    """20 in-brain intensity quantiles and the first 32 principal components (fitted on train) of each test scan."""
    from sklearn.utils.extmath import randomized_svd

    prep = zscore_in_brain if zscored else (lambda a: a.astype(np.float32).reshape(len(a), -1))
    tr, te = prep(train), prep(test)
    q = np.stack([np.quantile(row[row != 0], QUANTILES) for row in te])
    mean = tr.mean(0)
    _, _, vt = randomized_svd(tr - mean, COMPONENTS, random_state=0)
    pcs = (te - mean) @ vt.T
    return np.column_stack([q, pcs]), pcs


def ridge_r2_cv(x, y, folds=5, seed=0):
    """5-fold ridge R2 of each column of y from x."""
    from sklearn.linear_model import RidgeCV

    order = np.random.default_rng(seed).permutation(len(x))
    parts = np.array_split(order, folds)
    pred = np.zeros_like(y, dtype=np.float64)
    for k in range(folds):
        test = parts[k]
        fit = np.concatenate([parts[j] for j in range(folds) if j != k])
        xf, xt = standardize(x[fit], x[test])
        pred[test] = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(xf, y[fit]).predict(xt)
    ss = ((y - y.mean(0)) ** 2).sum(0)
    return [round(float(1 - ((y[:, j] - pred[:, j]) ** 2).sum() / ss[j]), 4) for j in range(y.shape[1])]


def synthetic(out, bank, style, bundles, n_train=1000):
    bank, cache = Path(bank), np.load(style, allow_pickle=True)
    keys = {"t1": "t1_04", "flair": "flair"}
    report = {"settings": {"bank": bank.name, "train subjects": n_train, "quantiles": len(QUANTILES),
                           "components": COMPONENTS}, "A1": {}, "A2": {}}
    pcs = {}
    for view, key in keys.items():
        train = np.load(bank / f"train_{key}.npy", mmap_mode="r")[:n_train]
        test = np.load(bank / f"test_{key}.npy", mmap_mode="r")
        targets = np.asarray(cache[view], dtype=np.float64)
        if len(targets) != len(test):
            raise SystemExit(f"{view}: {len(targets)} style targets for {len(test)} test scans")
        for name, z in (("raw", False), ("z-scored", True)):
            feats, p = summaries(train, test, z)
            report["A1"][f"{view}/{name}"] = dict(zip(("gain", "bias", "noise"), ridge_r2_cv(feats, targets)))
            pcs[(view, name)] = p
            print(f"A1 {view} {name}: {report['A1'][f'{view}/{name}']}", flush=True)
    for name in ("raw", "z-scored"):
        report["A2"][f"image {name}"] = cross_view_cv(pcs[("t1", name)], pcs[("flair", name)])
        print(f"A2 image {name}: {report['A2'][f'image {name}']}", flush=True)
    for label, path in bundles.items():
        d = np.load(path, allow_pickle=True)
        report["A2"][label] = cross_view_cv(np.asarray(d["emb_view1"], np.float64), np.asarray(d["emb_view2"], np.float64))
        print(f"A2 {label}: {report['A2'][label]}", flush=True)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


# --- part B: ADNI ----------------------------------------------------------------------------------------------------

def adni(out, codes, floors, chart_dirs, bank):
    import adni_anchors as A

    reps, (ids_train, ids_held) = A.representations(codes, floors, chart_dirs, bank)
    method_charts = {A.chart_label(pick, k + 1) for pick, k in A.PICKS.values()}  # the method's charts only
    report = {"settings": {"train subjects": len(ids_train), "held-out subjects": len(ids_held)}, "B1": {}}
    for label, (kind, units, parent, train, held) in reps.items():
        if kind == "chart" and label not in method_charts:
            continue
        train, held = np.asarray(train, np.float64), np.asarray(held, np.float64)
        r = cross_view(train[0], train[1], held[0], held[1])
        report["B1"][label] = {"kind": kind, "units": int(units), "parent": parent, **r}
        print(f"B1 {label} ({kind}, {units}): {r}", flush=True)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def project_out(block, targets):
    """block with the directions that linearly predict each target (ridge, standardized) projected out."""
    from sklearn.linear_model import RidgeCV

    b = (block - block.mean(0)) / np.where(block.std(0) < 1e-12, 1.0, block.std(0))
    t = (targets - targets.mean(0)) / np.where(targets.std(0) < 1e-12, 1.0, targets.std(0))
    w = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(b, t).coef_.reshape(t.shape[1], -1).T  # (units, targets)
    q, _ = np.linalg.qr(w)
    return b - b @ q @ q.T


def wrap(original):
    """adni_confounding.adjustment_sets plus the anchors with one column left out, and the 20-unit code with its
    linear ventricle direction, or all six anchors' directions, projected out (per view)."""
    import adni_anchors as A
    import adni_confounding as C

    def sets(reps, rows_train, rows_held, subset, z):
        out = original(reps, rows_train, rows_held, subset, z)
        for j, col in enumerate(C.COLUMNS):
            out[f"anchors-{col}"] = np.delete(out["anchors"], j, axis=1)
        zz = np.asarray(z, dtype=np.float64)
        for view in A.VIEWS:
            code = out[f"20/code/{view}"]
            out[f"20/code-ventricle/{view}"] = project_out(code, zz[:, [C.COLUMNS.index("ventricle")]])
            out[f"20/code-anchors/{view}"] = project_out(code, zz)
        return out

    return sets


def control(out, anchors, tables, manifest, codes, floors, charts, bank, seeds, jobs, adnimerge=None):
    import adni_confounding as C

    original = C.adjustment_sets
    C.adjustment_sets = wrap(original)
    try:
        C.score(out, anchors, adnimerge, codes, floors, charts, bank, manifest, seeds=seeds, jobs=jobs, tables=tables)
    finally:
        C.adjustment_sets = original


# --- rules -----------------------------------------------------------------------------------------------------------

def rules(directory, summary=None):
    d = Path(directory)
    syn = json.loads((d / "s133_synthetic.json").read_text())
    adn = json.loads((d / "s133_adni.json").read_text())
    score = json.loads((d / "score.json").read_text())
    lines = ["== Stage 133 rules"]
    a1 = syn["A1"]
    raw_ok = all(a1[f"{v}/raw"][s] >= KEEPS for v in ("t1", "flair") for s in ("gain", "bias"))
    gone = all(a1[f"{v}/z-scored"][s] <= REMOVES for v in ("t1", "flair") for s in ("gain", "bias"))
    stays = any(a1[f"{v}/z-scored"][s] >= STAYS for v in ("t1", "flair") for s in ("gain", "bias"))
    z = "removes the style" if raw_ok and gone else "does not" if stays else "partly"
    lines.append("   Z, R2 of gain / bias / noise from the images, raw -> z-scored: " + "; ".join(
        f"{v} " + " / ".join(f"{a1[f'{v}/raw'][s]:.2f}->{a1[f'{v}/z-scored'][s]:.2f}" for s in ("gain", "bias", "noise"))
        for v in ("t1", "flair")) + f"  => {z}")

    def med(values):
        return round(float(np.median(values)), 3) if values else None

    groups = {"synthetic autoencoder": [v for k, v in syn["A2"].items() if k.startswith("ae")],
              "synthetic contrastive": [v for k, v in syn["A2"].items() if k.startswith(("c8", "p10"))]}
    b1 = adn["B1"]
    groups["ADNI autoencoder"] = [v for k, v in b1.items() if k == "autoencoder"]
    groups["ADNI untrained autoencoder"] = [v for k, v in b1.items() if k == "autoencoder@untrained"]
    groups["ADNI contrastive codes"] = [v for k, v in b1.items() if v["kind"] == "code" and k != "autoencoder"]
    groups["ADNI charts"] = [v for k, v in b1.items() if v["kind"] == "chart"]
    groups["ADNI twins"] = [v for k, v in b1.items() if v["kind"] == "floor" and k != "autoencoder@untrained"]
    medians = {g: {t: med([x[t] for x in vs]) for t in ("kernel", "linear")} for g, vs in groups.items()}
    medians["synthetic image (raw)"] = syn["A2"]["image raw"]
    medians["synthetic image (z-scored)"] = syn["A2"]["image z-scored"]
    if "image" in b1:
        medians["ADNI image (64 PCA)"] = {t: b1["image"][t] for t in ("kernel", "linear")}
    s_ae, a_ae = medians["synthetic autoencoder"]["kernel"], medians["ADNI autoencoder"]["kernel"]
    v = ("ADNI's autoencoder is mostly shared" if a_ae >= SHARED and a_ae - s_ae >= BEYOND else
         "the same" if abs(a_ae - s_ae) <= SAME else "unresolved")
    lines.append("   V, cross-view R2 (kernel | linear), medians: " + "; ".join(
        f"{g} {m['kernel']:.2f} | {m['linear']:.2f}" for g, m in medians.items() if m["kernel"] is not None)
        + f"  => {v}")
    g = score["effects"]["all"]["rbf"]["G"]
    code = [g[f"20/code/{vw}"]["removed"] for vw in ("T1", "FLAIR")]
    vent = [g[f"20/code-ventricle/{vw}"]["removed"] for vw in ("T1", "FLAIR")]
    allx = [g[f"20/code-anchors/{vw}"]["removed"] for vw in ("T1", "FLAIR")]
    drop = float(np.median(np.subtract(code, vent)))
    p = "sees a missing factor" if drop >= SEES else "blind" if drop <= BLIND else "partly"
    loo = {k: round(e["removed"], 3) for k, e in g.items() if k.startswith("anchors")}
    lines.append(f"   P, task G (all subjects, rbf): 20-unit code {code[0]:.3f} / {code[1]:.3f}; minus its ventricle "
                 f"direction {vent[0]:.3f} / {vent[1]:.3f}; minus all six anchors' {allx[0]:.3f} / {allx[1]:.3f}; "
                 f"drop {drop:+.3f}  => {p}")
    lines.append("   leave one anchor out: " + "; ".join(f"{k} {x:.2f}" for k, x in loo.items()))
    report = {"Z": z, "V": v, "P": p, "medians": medians, "drop": round(drop, 3), "anchors": loo,
              "code": code, "minus ventricle": vent, "minus anchors": allx}
    (d / "rules.json").write_text(json.dumps(report, indent=1) + "\n")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return report


def named(items):
    return {label: Path(path) for label, path in (item.split("=", 1) for item in items)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("out", type=Path)
    s.add_argument("--bank", type=Path, required=True)
    s.add_argument("--style", type=Path, required=True)
    s.add_argument("--bundles", nargs="+", required=True)
    s.add_argument("--train", type=int, default=1000)
    a = sub.add_parser("adni")
    a.add_argument("out", type=Path)
    c = sub.add_parser("control")
    c.add_argument("out", type=Path)
    c.add_argument("--anchors", type=Path, required=True)
    c.add_argument("--tables", nargs=2, type=Path, required=True)
    c.add_argument("--manifest", type=Path)
    c.add_argument("--seeds", type=int, default=20)
    c.add_argument("--jobs", type=int, default=8)
    for q in (a, c):
        q.add_argument("--codes", nargs="+", required=True)
        q.add_argument("--floors", nargs="+", default=[])
        q.add_argument("--charts", nargs="+", type=Path, default=[])
        q.add_argument("--bank", type=Path)
    r = sub.add_parser("rules")
    r.add_argument("directory", type=Path)
    r.add_argument("--summary", type=Path)
    x = p.parse_args()
    if x.cmd == "synthetic":
        synthetic(x.out, x.bank, x.style, named(x.bundles), x.train)
    elif x.cmd == "adni":
        adni(x.out, named(x.codes), named(x.floors), x.charts, x.bank)
    elif x.cmd == "control":
        control(x.out, x.anchors, tuple(x.tables), x.manifest, named(x.codes), named(x.floors), x.charts, x.bank,
                x.seeds, x.jobs)
    else:
        rules(x.directory, x.summary)


if __name__ == "__main__":
    main()
