"""Stage 255's statistic (rules in causal/stage255/NOTES.md, written 17 Dec 2026 about 17:20, before this code and before
any result): stage 240's readout with the acquisition labels removed inside each of the readout's folds (rule S), and
stage 106's acquisition audit on each seed's parts (rule A). Shared by the scorer (score255.py, cluster) and check P
(test_score255.py, PC), so the two cannot drift.

Arms, each over the readout's folds (code_to_code.fold_list; fitting rows F, held rows H):
  A_none  stage 240's readout itself: core240.read on stage 240's two tables (own_parts.own fitted on the training
          subjects). Gate G1 checks it against stage 240's score.json.
  A_fold  both tables built inside the fold (own_parts.own on F's rows), nothing removed: what moving the tables inside
          the folds changes by itself (described).
  A_tgt   A_fold after every measure loses its ridge fit on the acquisition design, fitted on F (described; the audit's
          item 4 fix alone).
  A_both  A_tgt, and every unit of the code in each view loses the same kind of fit, also fitted on F (rule S).
No held row enters anything that builds its own target or code. K' (recross.predict_k) is fitted on F's adjusted rows
and predicts H's, as stage 240's readout does. Torch-free.
Run with PYTHONPATH=<stage255>:<stage240>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:
out/regional_pilot_20261028/shim:.
"""

import numpy as np

import adni_anchors as A
import adni_audit as AU
import code_to_code as T
import core240 as C
import own_parts as O
import recross as RC
import width as W

TABLES = C.TABLES  # (("whole", 0), ("own", 5))
SETS = ("heldout", "all")
RULE_SET = C.RULE_SET  # "heldout"
VIEWS = C.VIEWS
SEEDS = (42, 1, 2)
ARMS = ("A_fold", "A_tgt", "A_both")
PENALTY = 1e-3  # the acquisition fit's ridge penalty per fitting row (NOTES, "Terms")
ACQUISITION = ("site", "t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength")  # name_content's
RULE_A_LABELS = AU.RULED_SCANNER  # site, T1 protocol family, ADNI4 protocol (stage 106's B1)
SHUFFLES = 100
CARRY_SEEDS = 2  # rule A: above the shuffles in at least two of the three seeds, one label, one view
# Stage 249 (sim/rules.json's m_J' and sim/n0r.json's 200 N0R draws at the chosen setting; a test recomputes them)
MARGINS = {"whole": 0.016114958608581746, "own": 0.014302623640138526}
RATIO_MARGINS = {"whole": 0.09407926268093374, "own": 0.16422715594429624}  # 95th pct of Delta_J / M(W) per draw
N0R_RANGE = {"whole": (0.15520549442482923, 0.19225746207485808),  # N0R's held-out M(W), 2.5-97.5 percentiles
             "own": (0.0611245329800465, 0.11926245480932632)}
UNRESOLVED_BELOW = 0.10  # A_both's M(W) on the whole table below this: rule S unresolved on both tables
READINGS = {
    "stands": "stage 240's reading stands on this table with acquisition removed: the seeds joined read more anatomy "
              "than one, beyond what curved re-encoding (stage 249) and the scanner, site and protocol labels carry",
    "not shown": "stage 240's reading is withdrawn on this table and replaced by: the seeds joined read more, but not "
                 "beyond the scanner, site and protocol labels; what they add may be scanner content",
    "unresolved": "unresolved",
}
NULL_NOTE = "with an uncalibrated null (stage 249's margin)"


# --- the acquisition design ------------------------------------------------------------------------------------------


def acquisition_design(info, ids, names=ACQUISITION):
    """The one-hot columns of the acquisition labels on ids (every id in info), side by side (name_content's form):
    classes counted on ids (adni_audit.label_codes: a protocol family's six commonest, other labels' values with at
    least 15 subjects), rarer and missing values in one pooled column per label. Also the kept classes per label and
    each label's pooled share."""
    lab = AU.label_codes(info, list(ids))
    x = np.concatenate([AU.one_hot(*lab[k]) for k in names], 1)
    classes = {k: len(lab[k][1]) for k in names}
    pooled = {k: float((lab[k][0] < 0).mean()) for k in names}
    return x, classes, pooled


def remover(a, fit, penalty=PENALTY):
    """z -> z minus its ridge fit on the design a (an unpenalized intercept; penalty times the number of fitting rows
    on the rest), fitted on the rows `fit` alone and applied to every row."""
    mu = a[fit].mean(0)
    ac = a[fit] - mu
    gram = ac.T @ ac + penalty * len(fit) * np.eye(a.shape[1])
    full = a - mu

    def apply(z):
        zf = z[fit]
        m = zf.mean(0)
        b = np.linalg.solve(gram, ac.T @ (zf - m))
        return z - m - full @ b

    return apply


# --- the readout -----------------------------------------------------------------------------------------------------


def fold_tables(x, fit, held, remove=None):
    """Both tables (own_parts.own at k = 0 and RULE_K) built on the fitting rows of x (the measures, readout order),
    after the removal if one is given: (fitting rows, held rows), the two tables side by side."""
    z = remove(x) if remove is not None else x
    parts = [O.own(z[fit], z[held], k)[:2] for _, k in TABLES]
    return np.hstack([p[0] for p in parts]), np.hstack([p[1] for p in parts])


def predict_fold(x, fit, held, y_fit):
    """recross.cross_predict's step for one fold: x standardized on the fitting rows, K' fitted there."""
    x_fit, x_held = T.standardize(x[fit], x[held])
    return RC.predict_k(x_fit, x_held, y_fit)["kernel"]


def cross_kernel(x, targets_of, folds, remove_of=None):
    """Every row's K' prediction from the other folds, with each fold's targets from targets_of(fit, held) -> (y_fit,
    y_held) and, if remove_of is given, the code first passed through remove_of(fit). With fixed targets and no
    removal this is recross.cross_predict's kernel readout (a test checks it)."""
    n = len(x)
    ys = pred = None
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        y_fit, y_held = targets_of(fit, held)
        xx = remove_of(fit)(x) if remove_of is not None else x
        p = predict_fold(xx, fit, held, y_fit)
        if ys is None:
            ys, pred = np.zeros((n, y_held.shape[1])), np.zeros((n, y_held.shape[1]))
        ys[held], pred[held] = y_held, p
    return ys, pred


def readout_rows(rep, v, rows_tr, rows_he):
    return np.concatenate([np.asarray(rep[3][v], dtype=np.float64)[rows_tr],
                           np.asarray(rep[4][v], dtype=np.float64)[rows_he]])


def counts_for(n, n_tr):
    """Stage 181's resamples on every readout subject and on the held-out ones (core240.anatomy's)."""
    return {"all": C.counts_of(A.boot_indices(n, seed=C.SEED), n),
            "heldout": C.counts_of(A.boot_indices(n - n_tr, seed=C.SEED), n - n_tr)}


def split_tables(r2_all, boot_all, edges):
    """core240.anatomy's per-table slices of one cross-fit over both tables side by side."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        r2 = {s: {lab: {v: {"kernel": r["kernel"][lo:hi]} for v, r in per.items()} for lab, per in d.items()}
              for s, d in r2_all.items()}
        boot = {s: {lv: b[:, lo:hi] for lv, b in d.items()} for s, d in boot_all.items()}
        out.append((r2, boot))
    return out


def none_arm(reps, rows_tr, rows_he, x_tr, x_he, groups, contrasts, readable=None):
    """A_none: core240.anatomy's computation (the same calls in the same order: stage 240's tables, core240.read over
    the readout's folds, core240.statistics), also returning each table's readable mask and per-measure values. With
    readable=None the masks come from reps["image"], as stage 240's; otherwise they are the given ones."""
    n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
    folds = T.fold_list(n)
    counts = counts_for(n, n_tr)
    tables = [np.vstack(O.own(x_tr, x_he, k)[:2]) for _, k in TABLES]
    r2_all, boot_all = C.read(reps, rows_tr, rows_he, np.hstack(tables), folds, counts, SETS)
    edges = np.cumsum([0] + [y.shape[1] for y in tables])
    out, masks, pers = {"subjects": {"train": n_tr, "heldout": n - n_tr}}, {}, {}
    for (key, _), (r2, boot) in zip(TABLES, split_tables(r2_all, boot_all, edges)):
        if readable is None:
            img = r2["all"]["image"]
            mask = np.maximum(img["T1"]["kernel"], img["FLAIR"]["kernel"]) >= W.READABLE
        else:
            mask = readable[key]
        stats, per = C.statistics(r2, boot, mask, groups, contrasts)
        out[key], masks[key], pers[key] = stats, mask, per
    return out, masks, pers


def arm_predictions(reps, labels, rows_tr, rows_he, x_meas, acq):
    """A_fold's, A_tgt's and A_both's held-row targets (n, both tables' columns) and K' predictions per (label, view
    index), over the readout's folds. A_fold and A_tgt share one K' fit per fold (K' chooses per column, so this
    equals two fits up to round-off); A_both fits on its adjusted code."""
    n = len(rows_tr) + len(rows_he)
    folds = T.fold_list(n)
    codes = {(lab, v): readout_rows(reps[lab], v, rows_tr, rows_he) for lab in labels for v in range(len(VIEWS))}
    ys, pred = {}, {arm: {} for arm in ARMS}
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        rm = remover(acq, fit)
        y = {"A_fold": fold_tables(x_meas, fit, held), "A_tgt": fold_tables(x_meas, fit, held, rm)}
        y["A_both"] = y["A_tgt"]
        width = y["A_fold"][0].shape[1]
        for arm in ARMS:
            ys.setdefault(arm, np.zeros((n, width)))[held] = y[arm][1]
        stacked = np.hstack([y["A_fold"][0], y["A_tgt"][0]])
        for key, x in codes.items():
            p = predict_fold(x, fit, held, stacked)
            pred["A_fold"].setdefault(key, np.zeros((n, width)))[held] = p[:, :width]
            pred["A_tgt"].setdefault(key, np.zeros((n, width)))[held] = p[:, width:]
            pred["A_both"].setdefault(key, np.zeros((n, width)))[held] = predict_fold(rm(x), fit, held, y["A_both"][0])
    return ys, pred


def arm_statistics(y, pred, n_tr, readable, groups, contrasts, n_meas):
    """core240.statistics per table for one arm's held-row targets and predictions, over the fixed readable masks."""
    n = len(y)
    counts = counts_for(n, n_tr)
    r2 = {key: {} for key in SETS}
    boot = {key: {} for key in SETS}
    for (lab, v), p in pred.items():
        view = VIEWS[v]
        r2["all"].setdefault(lab, {})[view] = {"kernel": A.r2(y, p)}
        boot["all"][(lab, view)] = C.boot_r2(y, p, counts["all"])
        r2["heldout"].setdefault(lab, {})[view] = {"kernel": A.r2(y[n_tr:], p[n_tr:])}
        boot["heldout"][(lab, view)] = C.boot_r2(y[n_tr:], p[n_tr:], counts["heldout"])
    edges = np.cumsum([0] + [n_meas] * len(TABLES))
    out, pers = {}, {}
    for (key, _), (r2_t, boot_t) in zip(TABLES, split_tables(r2, boot, edges)):
        out[key], pers[key] = C.statistics(r2_t, boot_t, readable[key], groups, contrasts)
    return out, pers


def shift(per_a, per_b, readable, minus="C", plus="C_J", key=RULE_SET):
    """Delta_J in arm a minus Delta_J in arm b, paired over the same resamples (described)."""
    (pw_a, sw_a), (pj_a, sj_a) = per_a[minus][key], per_a[plus][key]
    (pw_b, sw_b), (pj_b, sj_b) = per_b[minus][key], per_b[plus][key]
    d = (pj_a - pw_a) - (pj_b - pw_b)
    ds = (sj_a - sw_a) - (sj_b - sw_b)
    return C.summary(d[readable].mean(), ds[:, readable].mean(1))


# --- the rules -------------------------------------------------------------------------------------------------------


def rule_s(stats, per, readable, table, whole_mw, w="C", j="C_J", key=RULE_SET):
    """Rule S on one table from A_both's statistics: the margin form (stage 249's m_J' inside N0R's M(W) range, the
    ratio margin outside it), the value, its interval and the verdict."""
    mw = stats["M"][w][key]["point"]
    out = {"M(W)": mw}
    if whole_mw < UNRESOLVED_BELOW:
        return out | {"verdict": "unresolved",
                      "why": f"A_both's M(W) on the whole table ({whole_mw:.4f}) is below {UNRESOLVED_BELOW}: the "
                             "adjustment removes too much"}
    lo, hi = N0R_RANGE[table]
    d = stats["delta"]["J" if j == "C_J" else f"{w}_J"][key]
    if lo <= mw <= hi:
        value, m, form = d, MARGINS[table], "fixed"
    else:
        (pw, sw), (pj, sj) = per[w][key], per[j][key]
        ratio = (pj - pw)[readable].mean() / pw[readable].mean()
        samples = (sj - sw)[:, readable].mean(1) / sw[:, readable].mean(1)
        value, m, form = C.summary(ratio, samples), RATIO_MARGINS[table], "ratio"
    if value["point"] >= m and value["lo"] > 0:
        verdict, why = "stands", None
    elif value["point"] < m:
        verdict, why = "not shown", None
    else:
        verdict, why = "unresolved", "at or above the margin, but the interval reaches 0"
    out |= {"form": form, "margin": m, "value": value, "Delta_J": d, "verdict": verdict}
    return out | ({"why": why} if why else {})


def reading_s(verdict, why=None):
    if verdict == "unresolved":
        return f"unresolved: {why}"
    return f"{READINGS[verdict]}; {NULL_NOTE}"


def carries(audit, labels=RULE_A_LABELS, seeds=SEEDS, need=CARRY_SEEDS):
    """Rule A: per label, the views in which O's balanced accuracy is above its shuffles' 95th percentile in at least
    `need` seeds. audit: seed -> view -> label -> {"balanced_accuracy", "null95"} (O, all subjects)."""
    out = {}
    for lab in labels:
        views = []
        for view in VIEWS:
            n = sum(1 for s in seeds if lab in audit.get(str(s), {}).get(view, {})
                    and "null95" in audit[str(s)][view][lab]
                    and audit[str(s)][view][lab]["balanced_accuracy"] > audit[str(s)][view][lab]["null95"])
            if n >= need:
                views.append(view)
        out[lab] = views
    return out


def reading_a(carried):
    labs = [lab for lab, views in carried.items() if views]
    if not labs:
        return "O carries none of the three labels"
    return "O carries " + ", ".join(f"{lab} ({' and '.join(carried[lab])})" for lab in labs)


# --- rule A's audit --------------------------------------------------------------------------------------------------


def audit_tasks(parts, ids_all, info, subsets, shuffle_subset="all", shuffle_part="own", seed=255,
                labels=ACQUISITION, rule_labels=RULE_A_LABELS, shuffles=SHUFFLES):
    """The logistic audits to run: (key, x, y) with key (subset, seed, part, view, label, shuffle index or -1).
    parts: seed -> part -> (training (2, n, d), new (2, m, d)); ids_all: training then new subject IDs; subsets:
    name -> boolean mask over ids_all. Classes are counted within each subset on its labelled subjects."""
    tasks, meta = [], {}
    for sub, mask in subsets.items():
        idx = np.flatnonzero(mask & np.array([s in info for s in ids_all]))
        lab = AU.label_codes(info, [ids_all[i] for i in idx])
        meta[sub] = {"subjects": int(len(idx)),
                     "classes": {k: len(lab[k][1]) for k in labels},
                     "kept": {k: int((lab[k][0] >= 0).sum()) for k in labels}}
        for s, p in parts.items():
            for part in ("own", "shared", "whole"):
                whole = np.concatenate([p[part][0], p[part][1]], axis=1)
                for v, view in enumerate(VIEWS):
                    x = whole[v][idx]
                    rng = np.random.default_rng([seed, int(s), v, sorted(subsets).index(sub)])
                    for k, name in enumerate(labels):
                        y, keep = lab[name]
                        if len(keep) < 2:
                            continue
                        tasks.append(((sub, str(s), part, view, name, -1), x, y))
                        if sub == shuffle_subset and part == shuffle_part and name in rule_labels:
                            for i in range(shuffles):
                                tasks.append(((sub, str(s), part, view, name, i), x, AU.shuffled(y, rng)))
    return tasks, meta


def audit_results(keys, scores, meta):
    """subset -> seed -> part -> view -> label -> {balanced_accuracy, chance, classes[, null95]}."""
    out, nulls = {}, {}
    for key, sc in zip(keys, scores):
        sub, s, part, view, name, i = key
        if i < 0:
            classes = meta[sub]["classes"][name]
            out.setdefault(sub, {}).setdefault(s, {}).setdefault(part, {}).setdefault(view, {})[name] = {
                "balanced_accuracy": float(sc), "chance": 1.0 / classes, "classes": classes}
        else:
            nulls.setdefault((sub, s, part, view, name), []).append(float(sc))
    for (sub, s, part, view, name), vals in nulls.items():
        out[sub][s][part][view][name]["null95"] = float(np.percentile(vals, 95))
        out[sub][s][part][view][name]["shuffles"] = len(vals)
    return out


def shares(parts, ids_all, info, mask):
    """Each part's share of variance the acquisition design predicts (adni_audit.shares: each unit's 5-fold ridge R2,
    averaged over units), per seed and view, on the labelled subjects in mask (described)."""
    idx = np.flatnonzero(mask & np.array([s in info for s in ids_all]))
    x, _, _ = acquisition_design(info, [ids_all[i] for i in idx])
    out = {}
    for s, p in parts.items():
        for part in ("own", "shared", "whole"):
            whole = np.concatenate([p[part][0], p[part][1]], axis=1)
            for v, view in enumerate(VIEWS):
                out.setdefault(str(s), {}).setdefault(part, {})[view] = float(np.mean(AU.shares(whole[v][idx], x)))
    return out
