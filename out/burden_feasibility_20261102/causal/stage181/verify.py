"""Stage 177 (rules in causal/stage177/NOTES.md, written 10 Dec about 19:35, before this code ran and before any of its
results): the triple check of stage 174 (diagnosis, AUC by ranks within folds), stage 173 (WMH, both scans and other
readouts) and stage 157's lesion lead (all autoencoder seeds).

    python verify.py score OUT.json --tables173 DIR --tables146 DIR --exports DIR --exports1 DIR --ae-dir157 DIR
        --ae64 NPZ --ae64s1 NPZ --ae64s2 NPZ --ae16 NPZ --bank3 DIR --bank2 DIR --anchors CSV --freesurfer CSV
        --manifest CSV --demographics CSV --apoe CSV --plasma CSV --mmse CSV                      # cluster, CPU
    python verify.py rules SCORE.json [--summary TXT] [--s154 JSON --s157 JSON]                 # PC

Amendment A1 (rules in NOTES.md, 10 Dec about 20:49, before any rerun): V2 and V3 read with K', stage 105's kernel with
its unpenalized least-squares stage replaced by ridge; the side-by-side check S; V2's FreeSurfer reference fixed; V4
re-reads stage 154's V and stage 157's both-scan gap, first with the old readout (replicas), then with K'.

Pinned beside this file: stage 173's new_labels.py, stage 174's diagnosis.py and their modules. Everything written is
an aggregate over subjects. Run from the repo root with
PYTHONPATH=<stage177>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import code_to_code as T
import diagnosis as DX
import name_content as N
import new_labels as NL

VIEWS = ("T1", "FLAIR")
SEEDS = (42, 1, 2)
C3 = NL.C3
REPEATS = (174, 175, 176, 177, 178)
TASKS = ("cn_ad", "cn_mci", "mci_ad")
FOLD_REPEATS = (141, 1, 2, 3, 4)  # V2 (c)
LESION = "ST128SV"
BOOT, SEED = 1000, 177
S_MARGIN = 0.02  # check S: both views side by side read at least the best single view minus this
REPLICA = 0.005  # V4: the old readout must reproduce stages 154 and 157 within this
ORIGINAL_PREDICT = A.predict


# --- amendment A1: the readout K' ----------------------------------------------------------------------------------


def kernel_ridge_first(kern, y):
    """panel_check.LooKernel.predict with its least-squares stage replaced by ridge (penalty by leave-one-out over
    stage 105's RIDGE_ALPHAS); the kernel stage and its leave-one-out choice of setting are unchanged."""
    from sklearn.linear_model import RidgeCV

    x_tr, x_te = kern.design_train[:, 1:], kern.design_test[:, 1:]
    first = RidgeCV(alphas=A.RIDGE_ALPHAS).fit(x_tr, y)
    resid = y - np.asarray(first.predict(x_tr)).reshape(y.shape)
    best = None
    for g, (lam, vec, _) in kern.kernels.items():
        proj, sq = vec.T @ resid, vec**2
        for a in kern.alphas:
            shrink = lam / (lam + a)
            loo = (resid - vec @ (shrink[:, None] * proj)) / (1 - sq @ shrink)[:, None]
            err = float((loo**2).sum())
            if best is None or err < best[0]:
                best = (err, g, a)
    _, g, a = best
    lam, vec, k_test = kern.kernels[g]
    beta = vec @ ((vec.T @ resid) / (lam + a)[:, None])
    return np.asarray(first.predict(x_te)).reshape(len(x_te), y.shape[1]) + k_test @ beta


def predict_prime(x_train, x_held, y_train):
    """adni_anchors.predict with "kernel" = K'; the old kernel kept as "kernel_old" (the same eigendecompositions)."""
    import panel_check
    from sklearn.linear_model import RidgeCV

    mean, sd = x_train.mean(0), x_train.std(0) + 1e-12
    ridge = RidgeCV(alphas=A.RIDGE_ALPHAS, alpha_per_target=True).fit((x_train - mean) / sd, y_train)
    kern = panel_check.LooKernel(x_train, x_held)
    cols = range(y_train.shape[1])
    new = np.column_stack([kernel_ridge_first(kern, y_train[:, [j]])[:, 0] for j in cols])
    old = np.column_stack([kern.predict(y_train[:, [j]])[0][:, 0] for j in cols])
    linear = np.asarray(ridge.predict((x_held - mean) / sd)).reshape(len(x_held), y_train.shape[1])
    return {"linear": linear, "kernel": new, "kernel_old": old}


class readout:
    """Within the block, every module's adni_anchors.predict is fn (they share one module object)."""

    def __init__(self, fn):
        self.fn = fn

    def __enter__(self):
        A.predict = self.fn

    def __exit__(self, *exc):
        A.predict = ORIGINAL_PREDICT


def summary(point, samples):
    samples = np.asarray(samples)[np.isfinite(samples)]
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def both(reps, name):
    x = N.stacked(reps[name])
    return np.concatenate([x[0], x[1]], axis=1)


def sides_v1(one_mm):
    return {"3mm": ([f"{C3}_s{s}@pc14" for s in SEEDS], ["ae64", "ae64_s1", "ae64_s2"]),
            "2mm": ([f"2mm_s{s}" for s in SEEDS], [f"ae96u20_s{s}" for s in SEEDS]),
            "1mm": ([f"1mm_s{s}" for s in one_mm], [f"ae192u20_s{s}" for s in SEEDS])}


# --- V1: diagnosis -----------------------------------------------------------------------------------------------


def make(model, seed, d):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC

    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    if model == "logistic":
        return LogisticRegressionCV(Cs=10, cv=inner, scoring="roc_auc", max_iter=5000)
    return GridSearchCV(SVC(kernel="rbf"), {"C": [0.1, 1.0, 10.0], "gamma": [0.3 / d, 1.0 / d, 3.0 / d]}, cv=inner,
                        scoring="roc_auc")


def rank_cv(x, y, seeds=REPEATS, model="logistic"):
    """Each subject's mean over repeats of its score's rank within its outer fold (scaled to (0, 1]), and the mean
    per-fold AUC."""
    from scipy.stats import rankdata
    from sklearn.model_selection import StratifiedKFold

    total, fold_aucs = np.zeros(len(y)), []
    for seed in seeds:
        for fit, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
            mean, sd = x[fit].mean(0), x[fit].std(0) + 1e-12
            m = make(model, seed, x.shape[1])
            m.fit((x[fit] - mean) / sd, y[fit])
            s = m.decision_function((x[held] - mean) / sd)
            total[held] += rankdata(s) / len(s)
            fold_aucs.append(DX.auc(y[held], s))
    return total / len(seeds), float(np.mean(fold_aucs))


def heldout_scores(x, y, train, seed=REPEATS[0]):
    fit, held = np.where(train)[0], np.where(~train)[0]
    mean, sd = x[fit].mean(0), x[fit].std(0) + 1e-12
    m = make("logistic", seed, x.shape[1])
    m.fit((x[fit] - mean) / sd, y[fit])
    return held, m.decision_function((x[held] - mean) / sd)


def anchor_features(anchors_csv, manifest, train_ids):
    """Stage 105's anchors: icv and the six others residualized on icv by a line fitted on training subjects."""
    values, _, _ = A.load_anchors(anchors_csv, manifest=manifest)
    full = {s: v for s, v in values.items() if np.isfinite(v).all()}
    fit = [s for s in full if s in train_ids]
    icv = np.array([full[s][0] for s in fit])
    out = {s: [v[0]] for s, v in full.items()}
    for j in range(1, len(A.ANCHORS)):
        slope, intercept = np.polyfit(icv, np.array([full[s][j] for s in fit]), 1)
        for s, v in full.items():
            out[s].append(v[j] - (intercept + slope * v[0]))
    return {s: np.array(v) for s, v in out.items()}


def paired_delta(scores_c, scores_a, y, idx):
    c = np.median([DX.auc(y, s) for s in scores_c])
    a = np.median([DX.auc(y, s) for s in scores_a])
    cb = np.median([DX.boot_auc(y, s, idx) for s in scores_c], axis=0)
    ab = np.median([DX.boot_auc(y, s, idx) for s in scores_a], axis=0)
    return {"contrastive": float(c), "autoencoder": float(a), "delta": summary(c - a, cb - ab)}


def v1(reps, all_ids, train_ids, labels, one_mm, anchors_csv, manifest):
    sides = sides_v1(one_mm)
    full3 = [f"{C3}_s{s}" for s in SEEDS]
    names = sorted({n for cs, aes in sides.values() for n in cs + aes} | set(full3))
    feats = {n: both(reps, n) for n in names}
    at = {s: i for i, s in enumerate(all_ids)}
    anchors = anchor_features(anchors_csv, manifest, train_ids)
    out = {}
    for task in TASKS:
        lab = labels[task]
        subjects = [s for s in all_ids if s in lab]
        rows = np.array([at[s] for s in subjects])
        y = np.array([lab[s] for s in subjects])
        idx = np.random.default_rng(SEED).integers(0, len(y), size=(BOOT, len(y)))
        block = {"n": len(y), "positives": int(y.sum()), "auc": {}, "fold_auc": {}, "svm_auc": {}}
        scores, svm = {}, {}
        for n in names:
            scores[n], block["fold_auc"][n] = rank_cv(feats[n][rows], y)
            block["auc"][n] = DX.auc(y, scores[n])
            if n not in full3:
                svm[n], _ = rank_cv(feats[n][rows], y, seeds=REPEATS[:1], model="svm")
                block["svm_auc"][n] = DX.auc(y, svm[n])
        block["X_prime"] = {res: paired_delta([scores[c] for c in cs], [scores[a] for a in aes], y, idx)
                            for res, (cs, aes) in sides.items() if cs}
        block["svm"] = {res: paired_delta([svm[c] for c in cs], [svm[a] for a in aes], y, idx)
                        for res, (cs, aes) in sides.items() if cs}
        block["apart"] = {}
        for res, (cs, aes) in sides.items():
            c, a = [block["auc"][x] for x in cs], [block["auc"][x] for x in aes]
            block["apart"][res] = "contrastive above" if min(c) > max(a) else \
                "autoencoder above" if max(c) < min(a) else "overlap"
        model_res = {"contrastive": {"3mm_full": full3, "2mm": sides["2mm"][0], "1mm": sides["1mm"][0]},
                     "autoencoder": {"3mm_full": sides["3mm"][1], "2mm": sides["2mm"][1], "1mm": sides["1mm"][1]}}
        block["resolution"] = {}
        for model, by in model_res.items():
            for a_res, b_res in (("1mm", "2mm"), ("2mm", "3mm_full")):
                if not by[a_res]:
                    continue
                d = paired_delta([scores[x] for x in by[a_res]], [scores[x] for x in by[b_res]], y, idx)
                block["resolution"][f"{model} {a_res} − {b_res}"] = {"from": d["autoencoder"], "to": d["contrastive"],
                                                                      "delta": d["delta"]}
        # held-out test
        train = np.array([s in train_ids for s in subjects])
        held_y = y[~train]
        hidx = np.random.default_rng(SEED + 1).integers(0, len(held_y), size=(BOOT, len(held_y)))
        hs = {n: heldout_scores(feats[n][rows], y, train)[1] for n in names if n not in full3}
        block["heldout"] = {"n": int(len(held_y)), "positives": int(held_y.sum()),
                            **{res: paired_delta([hs[c] for c in cs], [hs[a] for a in aes], held_y, hidx)
                               for res, (cs, aes) in sides.items() if cs}}
        # FreeSurfer's anchors, paired on their subjects
        sub = [i for i, s in enumerate(subjects) if s in anchors]
        ys = y[sub]
        aidx = np.random.default_rng(SEED + 2).integers(0, len(ys), size=(BOOT, len(ys)))
        fx = np.array([anchors[subjects[i]] for i in sub])
        fs_score, _ = rank_cv(fx, ys, seeds=REPEATS[:2])
        fs_b = DX.boot_auc(ys, fs_score, aidx)
        block["anchors"] = {"n": len(ys), "positives": int(ys.sum()), "auc": DX.auc(ys, fs_score), "against": {}}
        for res, (cs, aes) in sides.items():
            for model, labs in (("contrastive", cs), ("autoencoder", aes)):
                if not labs:
                    continue
                ss = [rank_cv(feats[x][rows][sub], ys, seeds=REPEATS[:2])[0] for x in labs]
                med = float(np.median([DX.auc(ys, s) for s in ss]))
                medb = np.median([DX.boot_auc(ys, s, aidx) for s in ss], axis=0)
                block["anchors"]["against"][f"{model} {res}"] = summary(med - block["anchors"]["auc"], medb - fs_b)
        out[task] = block
        print(f"V1 {task}: X' " + "; ".join(f"{r} {d['delta']['point']:+.3f}" for r, d in block["X_prime"].items()),
              flush=True)
    return out


def label_check(tables146, anchors_csv, manifest, values, all_ids):
    """Counts of the manifest's group against DXSUM's diagnosis nearest the scan within 180 days."""
    import biomarker_graph as G
    import more_labels as M

    main = G.main_subjects(anchors_csv, manifest)
    dx = M.rows_by_subject(Path(tables146) / M.TABLES["diagnosis"], ("EXAMDATE", "USERDATE"))
    table = {}
    for s in all_ids:
        group = values.get(s, {}).get("diagnosis")
        if group is None or s not in main:
            continue
        near = M.nearest(dx.get(s, []), main[s][0], 180, M.diagnosis)
        key = f"group {int(group)} / DXSUM {'none' if near is None else int(near)}"
        table[key] = table.get(key, 0) + 1
    return dict(sorted(table.items()))


# --- V2: WMH -----------------------------------------------------------------------------------------------------


def cross_read_all(x, y, cov, folds):
    """new_labels.cross_read (the adjusted form) with every readout A.predict returns: (ya, {readout: pa})."""
    n, k = y.shape
    ya, pa = np.zeros((n, k)), {}
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        d_fit = np.column_stack([np.ones(len(fit)), cov[fit]])
        d_held = np.column_stack([np.ones(len(held)), cov[held]])
        coef = np.linalg.lstsq(d_fit, y[fit], rcond=None)[0]
        a_fit, a_held = y[fit] - d_fit @ coef, y[held] - d_held @ coef
        p = A.predict(np.asarray(x[fit], dtype=np.float64), np.asarray(x[held], dtype=np.float64), a_fit)
        for ro, v in p.items():
            pa.setdefault(ro, np.zeros((n, k)))[held] = v
        ya[held] = a_held
    return ya, pa


def cross_read_any(x, y, cov, folds, readout="kernel"):
    """cross_read_all with one readout (kernel, or linear: ridge by leave-one-out)."""
    ya, pa = cross_read_all(x, y, cov, folds)
    return ya, pa[readout]


def freesurfer_vectors(raw, cols, ids, min_share=0.9):
    """Stage 138's table as vectors: icv and every measure column finite for at least min_share of ids; then the ids
    finite in all of them. raw: subject -> (icv, {code: value}, qc). Returns (rows into ids, matrix, columns kept)."""
    have = [i for i, s in enumerate(ids) if s in raw]
    vec = {i: [raw[ids[i]][0]] + [raw[ids[i]][1].get(c, np.nan) for c in cols] for i in have}
    m = np.array([vec[i] for i in have], dtype=float) if have else np.zeros((0, len(cols) + 1))
    keep = np.isfinite(m).mean(0) >= min_share if len(m) else np.zeros(len(cols) + 1, bool)
    m = m[:, keep]
    ok = np.isfinite(m).all(1)
    return [have[j] for j in np.where(ok)[0]], m[ok], int(keep.sum())


def check_s(both_r2, single_r2, margin=S_MARGIN):
    """Check S for one code: side by side at least its best single view minus margin."""
    best = max(single_r2.values())
    return {"both": float(both_r2), **{v: float(r) for v, r in single_r2.items()}, "pass": bool(both_r2 >= best - margin)}


def delta_r2(results, c_labels, a_labels, rows=None):
    """results: label -> (ya, pa, counts) on the same rows; Δ = median R2 (contrastive) - median R2 (autoencoder)."""
    def r2(lab):
        ya, pa, counts = results[lab]
        if rows is not None:
            ya, pa = ya[rows], pa[rows]
        return T.pooled(ya, pa), T.boot_pooled(ya, pa, counts)
    cs = [r2(x) for x in c_labels if x in results]
    aes = [r2(x) for x in a_labels if x in results]
    c, a = float(np.median([v[0] for v in cs])), float(np.median([v[0] for v in aes]))
    cb, ab = np.median([v[1] for v in cs], axis=0), np.median([v[1] for v in aes], axis=0)
    return {"contrastive": c, "autoencoder": a, "per_seed": {"contrastive": [v[0] for v in cs],
                                                              "autoencoder": [v[0] for v in aes]},
            "delta": summary(c - a, cb - ab)}


def v2(reps, all_ids, train_ids, values, acq, one_mm, a):
    import shared_measures as SM

    sides = {"2mm": ([f"2mm_s{s}" for s in SEEDS], [f"ae96u20_s{s}" for s in SEEDS]),
             "1mm": ([f"1mm_s{s}" for s in one_mm], [f"ae192u20_s{s}" for s in SEEDS])}
    rows = np.array([i for i, s in enumerate(all_ids) if "wmh_ucd" in values[s] and s in acq])
    ids = [all_ids[i] for i in rows]
    y = np.array([[values[s]["wmh_ucd"]] for s in ids])
    cov = np.array([acq[s] for s in ids], dtype=np.float64)
    n = len(ids)
    folds = T.fold_list(n)
    counts = T.counts_of(n, seed=SEED)
    labels = sorted({x for cs, aes in sides.values() for x in cs + aes if x in reps})
    out = {"n": n}
    for res, (cs, aes) in sides.items():
        if not cs:
            continue
        block = {}
        # (a) both views side by side (K'), the old kernel described; check S against each single view
        full = {lab: cross_read_all(both(reps, lab)[rows], y, cov, folds) for lab in cs + aes}
        block["a_both_views"] = delta_r2({lab: (ya, pa["kernel"], counts) for lab, (ya, pa) in full.items()}, cs, aes)
        block["a_both_views_old_kernel"] = delta_r2(
            {lab: (ya, pa["kernel_old"], counts) for lab, (ya, pa) in full.items()}, cs, aes)
        single = {lab: {view: cross_read_any(N.stacked(reps[lab])[vi][rows], y, cov, folds)
                        for vi, view in enumerate(VIEWS)} for lab in cs + aes}
        block["S"] = {lab: check_s(T.pooled(full[lab][0], full[lab][1]["kernel"]),
                                   {view: T.pooled(*single[lab][view]) for view in VIEWS}) for lab in cs + aes}
        # (b) linear, (c) fold repeats, per view
        for view_i, view in enumerate(VIEWS):
            xs = {lab: N.stacked(reps[lab])[view_i][rows] for lab in cs + aes}
            r = {lab: (*cross_read_any(xs[lab], y, cov, folds, "linear"), counts) for lab in cs + aes}
            block[f"b_linear|{view}"] = delta_r2(r, cs, aes)
            rep_r = []
            for fs in FOLD_REPEATS:
                fl = T.fold_list(n, seed=fs)
                rep_r.append({lab: (*cross_read_any(xs[lab], y, cov, fl), counts) for lab in cs + aes})
            per = [delta_r2(rr, cs, aes) for rr in rep_r]
            block[f"c_fold_repeats|{view}"] = {
                "contrastive": float(np.mean([p["contrastive"] for p in per])),
                "autoencoder": float(np.mean([p["autoencoder"] for p in per])),
                "delta": {"point": float(np.mean([p["delta"]["point"] for p in per])),
                          "lo": float(np.mean([p["delta"]["lo"] for p in per])),
                          "hi": float(np.mean([p["delta"]["hi"] for p in per]))},
                "per_repeat": [p["delta"]["point"] for p in per]}
            # (d) held-out: one fold, the bank's validation and test subjects
            held = np.array([i for i, s in enumerate(ids) if s not in train_ids])
            hcounts = T.counts_of(len(held), seed=SEED + 1)
            r = {}
            for lab in cs + aes:
                ya, pa = cross_read_any(xs[lab], y, cov, [held])
                r[lab] = (ya[held], pa[held], hcounts)
            block[f"d_heldout|{view}"] = {**delta_r2(r, cs, aes), "n": int(len(held))}
            # (e) same-visit subjects only
            _, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
            keep = np.array([i for i, s in enumerate(ids) if s in near])
            kf = T.fold_list(len(keep))
            kc = T.counts_of(len(keep), seed=SEED + 2)
            r = {lab: (*cross_read_any(xs[lab][keep], y[keep], cov[keep], kf), kc) for lab in cs + aes}
            block[f"e_same_visit|{view}"] = {**delta_r2(r, cs, aes), "n": int(len(keep))}
        out[res] = block
        print(f"V2 {res}: both views Δ {block['a_both_views']['delta']}", flush=True)
    # FreeSurfer's whole table as a reference, on its subjects
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    fs_ids, fx, n_cols = freesurfer_vectors(raw, cols, ids)
    if len(fs_ids) >= 100:
        fl = T.fold_list(len(fs_ids))
        ya, pa = cross_read_all(fx, y[fs_ids], cov[fs_ids], fl)
        out["freesurfer_table"] = {"n": len(fs_ids), "columns": n_cols, "r2": T.pooled(ya, pa["kernel"]),
                                   "r2_linear": T.pooled(ya, pa["linear"])}
    return out


# --- V3: the lesion lead ------------------------------------------------------------------------------------------


def both_rep(rep):
    kind, units, parent, tr, he = rep
    tr2 = np.concatenate(list(np.asarray(tr, dtype=np.float64)), axis=1)
    he2 = np.concatenate(list(np.asarray(he, dtype=np.float64)), axis=1)
    return ("both", tr2.shape[1], parent, np.stack([tr2, tr2]), np.stack([he2, he2]))


def v3(reps, ids, one_mm, a):
    import own_parts as O
    import shared_measures as SM

    labels = [f"2mm_s{s}" for s in SEEDS] + [f"ae96u20_s{s}" for s in SEEDS] + [f"1mm_s{s}" for s in one_mm] \
        + [f"ae192u20_s{s}" for s in SEEDS]
    wanted = {lab: reps[lab] for lab in labels}
    wanted.update({f"{lab}|both": both_rep(reps[lab]) for lab in labels})
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    if LESION not in names:
        return {"missing": LESION}
    j = names.index(LESION)
    out = {"subjects": {"train": len(rows_tr), "heldout": len(rows_he)}}
    for k, seed in ((0, 100), (5, 105)):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        r2, _ = O.read(wanted, rows_tr, rows_he, y_tr[:, [j]], y_he[:, [j]], seed=seed, boot_n=10)
        out["whole" if k == 0 else "own"] = {lab: {v: float(r2[lab][v]["kernel"][0]) for v in VIEWS} for lab in wanted}
    return out


# --- V4: stages 154 and 157 re-read ------------------------------------------------------------------------------


def both_scans157(reps, counts, matched, res, ae_label, width=20):
    """compare157.both_scans with the autoencoder's label given (stage 157's seed 42, here ae96u20_s42 or
    ae192u20_s42): G with the partners and the autoencoder on the target's view, and with both views side by side."""
    import both_views as BV

    targets = [f"{res}_s{s}" for s in matched]
    r = T.with_reduced(dict(reps), targets, k=width)
    same = {t: [f"{p}@pc{width}" for p in targets if p != t] for t in targets}
    for label in {p for ps in same.values() for p in ps} | {ae_label}:
        r[label + BV.BOTH] = BV.both(r[label])
    partners = {"same": same, "both": {t: [p + BV.BOTH for p in ps] for t, ps in same.items()}}
    predictor = {"same": ae_label, "both": ae_label + BV.BOTH}
    pairs, boots = {}, {}
    for m in partners:
        for t in targets:
            for x in partners[m][t] + [predictor[m]]:
                if (t, x) not in pairs:
                    pairs[(t, x)], boots[(t, x)] = T.read_pair(r, t, x, counts)
    return {m: T.gap_block(pairs, boots, targets, partners[m], predictor[m])["G"] for m in partners}


def v4(reps, ids, one_mm):
    import both_views as BV

    missing = [x for x in list(T.TARGETS) + list(T.AES) if x not in reps]
    if missing:
        return {"missing": missing}
    out = {"154": {}, "157": {}}
    counts = T.counts_of(len(ids[1]), seed=157)
    for name, fn in (("old", ORIGINAL_PREDICT), ("prime", predict_prime)):
        with readout(fn):
            r = BV.part_a({x: reps[x] for x in list(T.TARGETS) + list(T.AES)})
            out["154"][name] = {m: {ae: r[m][ae]["G"] for ae in T.AES} for m in BV.MODES}
            print(f"V4 154 {name}: " + "; ".join(f"{m} {ae} {g['point']:+.3f}" for m, by in out["154"][name].items()
                                                  for ae, g in by.items()), flush=True)
            if len(one_mm) >= 2:
                out["157"][name] = {res: both_scans157(reps, counts, tuple(one_mm), res, f"{ae}_s42")
                                    for res, ae in (("2mm", "ae96u20"), ("1mm", "ae192u20"))}
                print(f"V4 157 {name}: " + "; ".join(f"{res} {m} {g['point']:+.3f}" for res, by in
                                                      out["157"][name].items() for m, g in by.items()), flush=True)
    return out


# --- score (cluster) -----------------------------------------------------------------------------------------------


def score(out, a):
    import added_value as V
    import swap_tests as S

    reps, ids, one_mm = NL.representations(a)
    all_ids = [str(s) for s in np.concatenate(ids)]
    train_ids = set(str(s) for s in ids[0])
    report = {"one_mm_seeds": one_mm, "subjects": len(all_ids)}
    clinical, _ = V.clinical(a.anchors, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    labels = DX.task_labels(clinical, {}, all_ids)
    report["label_check"] = label_check(a.tables146, a.anchors, a.manifest, clinical, all_ids)
    print(f"label check: {report['label_check']}", flush=True)
    report["readout"] = "K' (amendment A1)"
    with readout(predict_prime):
        report["V3"] = v3(reps, ids, one_mm, a)
        Path(out).write_text(json.dumps(report, indent=1))
        values, _, _ = NL.labels(a.tables173, a.anchors, all_ids, train_ids)
        acq = S.acquisition_table(a.manifest, a.anchors, all_ids)
        report["V2"] = v2(reps, all_ids, train_ids, values, acq, one_mm, a)
        Path(out).write_text(json.dumps(report, indent=1))
    report["V4"] = v4(reps, ids, one_mm)
    Path(out).write_text(json.dumps(report, indent=1))
    report["V1"] = v1(reps, all_ids, train_ids, labels, one_mm, a.anchors, a.manifest)
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_c(block):
    if any(not c["pass"] for c in block.get("S", {}).values()):
        return "not read (check S fails)"
    a = block["a_both_views"]["delta"]
    if a["lo"] <= 0:
        return "not confirmed"
    others = [block[f"{v}|{view}"]["delta"] for v in ("b_linear", "c_fold_repeats", "d_heldout", "e_same_visit")
              for view in VIEWS]
    if a["point"] >= 0.05 and all(d["point"] > 0 and d["lo"] > 0 for d in others):
        return "confirmed"
    return "partly"


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def rules_v4(v4_rep, s154, s157, lines):
    """V4's replicas against stage 154's score.json and stage 157's described.json, and the K' readings."""
    out = {}
    if "missing" in v4_rep:
        lines.append(f"   V4: not run (missing {v4_rep['missing']})")
        return {"V4": "not run"}
    gaps = {}
    if s154:
        old = json.loads(Path(s154).read_text())["A"]
        for m, by in v4_rep["154"]["old"].items():
            for ae, g in by.items():
                gaps[f"154 {m} {ae}"] = abs(g["point"] - old[m][ae]["G"]["point"])
    if s157 and v4_rep.get("157"):
        old = json.loads(Path(s157).read_text())["both_scans"]
        for res, by in v4_rep["157"]["old"].items():
            for m, g in by.items():
                gaps[f"157 {res} {m}"] = abs(g["point"] - old[res][m]["G"]["point"])
    replica = bool(gaps) and max(gaps.values()) <= REPLICA
    out["V4_replica"] = "holds" if replica else "fails"
    lines.append(f"   V4, stages 154 and 157 re-read; replica with the old readout {out['V4_replica']} (largest gap "
                 f"{max(gaps.values()) if gaps else float('nan'):.4f}, limit {REPLICA})")
    for name in ("old", "prime"):
        for m, by in v4_rep["154"][name].items():
            lines.append(f"     154 {name:<5} {m:<4} " + "; ".join(f"{ae} G {fmt(g)}" for ae, g in by.items()))
        for res, by in v4_rep.get("157", {}).get(name, {}).items():
            lines.append(f"     157 {name:<5} {res}: " + "; ".join(f"{m} G {fmt(g)}" for m, g in by.items()))
    if replica:
        g = v4_rep["154"]["prime"]["both"]["ae64"]
        out["V4_154"] = ("stage 154's V reading withdrawn: with K' the 64³ gap with both scans is above .062"
                         if g["lo"] > 0.062 else "stage 154's V reading stands under K'")
        lines.append(f"     -> {out['V4_154']}")
    return out


def rules(path, summary_path=None, s154=None, s157=None):
    rep = json.loads(Path(path).read_text())
    lines = ["== Stage 177: the triple check", f"   1 mm contrastive seeds: {rep['one_mm_seeds']}",
             "   label check (the manifest's group 0 CN / 1 MCI / 2 AD against DXSUM 1 CN / 2 MCI / 3 dementia, within "
             "180 days): " + "; ".join(f"{k} {v}" for k, v in rep["label_check"].items())]
    v = {}
    x = {task: blk["X_prime"] for task, blk in rep["V1"].items()}
    v["X_prime"] = DX.verdict_x(x)
    lines.append(f"   V1, X′ (AUC by ranks within folds, 5 repeats): {v['X_prime']}")
    for task, blk in rep["V1"].items():
        for res, cell in blk["X_prime"].items():
            vd = DX.verdict(cell["delta"])
            v[f"X_prime_{task}_{res}"] = vd
            svm = blk["svm"].get(res)
            held = blk["heldout"].get(res)
            lines.append(f"     {task:<7} {res}: contrastive {cell['contrastive']:.3f} vs autoencoder "
                         f"{cell['autoencoder']:.3f}, ΔAUC {fmt(cell['delta'])} -> {vd}; seeds {blk['apart'][res]}; "
                         f"SVM {fmt(svm['delta']) if svm else 'n/a'}; held-out (n {blk['heldout']['n']}) "
                         f"{fmt(held['delta']) if held else 'n/a'}")
        an = blk["anchors"]
        lines.append(f"       FreeSurfer's anchors on their {an['n']} subjects: AUC {an['auc']:.3f}; code − anchors: "
                     + "; ".join(f"{k} {fmt(d)}" for k, d in an["against"].items()))
        lines.append("       resolution: " + "; ".join(f"{k} {fmt(d['delta'])}" for k, d in blk["resolution"].items()))
    for res in ("2mm", "1mm"):
        blk = rep["V2"].get(res)
        if not blk:
            continue
        vc = verdict_c(blk)
        if res == "2mm":
            v["C"] = vc
        lines.append(f"   V2, WMH at {res} ({'rule C' if res == '2mm' else 'described, provisional'}): {vc}")
        for key, d in blk.items():
            if key == "S":
                continue
            extra = f", n {d['n']}" if "n" in d else ""
            lines.append(f"     {key:<22} C {d['contrastive']:.3f} vs AE {d['autoencoder']:.3f}, Δ {fmt(d['delta'])}{extra}")
        for lab, c in blk.get("S", {}).items():
            lines.append(f"     check S {lab:<14} both {c['both']:+.3f}; T1 {c['T1']:+.3f}; FLAIR {c['FLAIR']:+.3f} -> "
                         f"{'passes' if c['pass'] else 'FAILS'}")
    if "freesurfer_table" in rep["V2"]:
        f = rep["V2"]["freesurfer_table"]
        lines.append(f"     FreeSurfer's whole table ({f['columns']} columns) reads WMH at {f['r2']:.3f} (ridge "
                     f"{f['r2_linear']:.3f}) on its {f['n']} subjects")
    if "whole" in rep["V3"]:
        lines.append("   V3, FreeSurfer's T1 hypointensity (ST128SV), T1 | FLAIR; '|both' = both views side by side:")
        for part in ("whole", "own"):
            for lab, r in rep["V3"][part].items():
                lines.append(f"     {part:<5} {lab:<18} {r['T1']:+.3f} | {r['FLAIR']:+.3f}")
            fails = [lab for lab in rep["V3"][part] if not lab.endswith("|both") and f"{lab}|both" in rep["V3"][part]
                     and rep["V3"][part][f"{lab}|both"]["T1"] < max(rep["V3"][part][lab].values()) - S_MARGIN]
            v[f"S_V3_{part}"] = fails
            lines.append(f"     check S ({part}): {'every code passes' if not fails else 'fails: ' + ', '.join(fails)}")
    if "V4" in rep:
        v.update(rules_v4(rep["V4"], s154, s157, lines))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("tables173", "tables146", "exports", "exports1", "ae_dir157", "ae64", "ae64s1", "ae64s2", "ae16",
                 "bank3", "bank2", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--summary")
    r.add_argument("--s154")
    r.add_argument("--s157")
    a = ap.parse_args()
    if a.cmd == "score":
        a.tables = a.tables173  # new_labels.labels reads a.tables
        score(a.out, a)
    else:
        rules(a.score, a.summary, a.s154, a.s157)


if __name__ == "__main__":
    main()
