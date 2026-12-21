"""Stage 294 (rules in causal/stage294/NOTES.md, written 21 Dec before this code or any result): the parts of R_stop's
code and rule A, shared by null check N (sim294.py, PC) and the scorer (score294.py, cluster), so the two cannot drift.

Per pair (R_stop seed s with ae512 seed s) and view: z, R_stop's code standardized per unit on the training people; S,
z predicted from ae512's code by the label reader's ridge stage (stage 260's wide ridge grid, a penalty per unit by
leave-one-out, the input standardized on the fitting rows), cross-fitted over the five folds stage 287's measure used
(seed_stability.fold_list over all people); U = z - S. The control S_AA: ae512 seed s's code (standardized the same
way) predicted from ae512 seed s'. The reads are core281's (stage 281's reader). Rule A: d = M_S - (M_R + M_A) / 2.

Run with PYTHONPATH=<stage294>:<stage281>:<stage260>:<stage251>:<stage187>[:<stage90>]:<stage root>:shim:.:<stage222>.
"""

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
CONTROL_FROM = {42: 1, 1: 2, 2: 42}  # S_AA: ae512 seed s predicted from ae512 seed s'
CODES = ("R", "A", "S", "U", "SAA")
PREFIX = {"R": "Rstop", "A": "ae512", "S": "shared", "U": "extra", "SAA": "aeproj"}
NAMES = {"R": "R_stop", "A": "ae512", "S": "shared part (S)", "U": "extra part (U)", "SAA": "ae512 projected (S_AA)"}
LAYOUT = "layout: R_stop's lead comes from how it lays out content ae512 also holds"
CONTENT = "content: R_stop's lead needs content ae512 lacks"
SPLIT = "split"
NO_LEAD = "no lead to split"
PASS_RIGHT, PASS_OF = 8, 10  # null check N: each kind needs 8 of its 10 draws right and none the other way
REAL_LEAD = 0.0202  # stage 281's M_R - M_A over the 506 FreeSurfer features (.1563 - .1361), the pilot's target
PILOT_WITHIN = 0.008
C_A_GRID = (1.0, 2.0, 3.0, 4.0)
Q_GRID = (0.05, 0.1, 0.2, 0.3)


def labs(code):
    return [f"{PREFIX[code]}_s{s}" for s in SEEDS]


def ridge_grid():
    import score260

    return np.asarray(score260.GRIDS["wide"]["ridge"], dtype=float)


def folds_of(n):
    """The five folds stage 287's measure used, over all n people (stage 141's seed)."""
    import seed_stability as SS

    return SS.fold_list(n)


def check_folds(folds, n):
    """Every person in exactly one fold, so every prediction comes from a map fitted without its person (gate P)."""
    allr = np.sort(np.concatenate([np.asarray(f, dtype=int) for f in folds]))
    return bool(len(allr) == n and np.array_equal(allr, np.arange(n)))


def standardize_on(x, rows):
    x = np.asarray(x, dtype=np.float64)
    mean, sd = x[rows].mean(0), x[rows].std(0) + 1e-12
    return (x - mean) / sd


def cross_fit_ridge(x, y, folds, alphas):
    """y (n, k) predicted from x (n, d), each fold's rows by a ridge fitted on the other folds (x standardized on the
    fitting rows; a penalty per column of y by leave-one-out, as score260.make_predict_k's ridge stage). Returns the
    predictions and the penalties chosen (folds, k)."""
    import code_to_code as T
    from sklearn.linear_model import RidgeCV

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = len(y)
    pred, chosen = np.full(y.shape, np.nan), []
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        x_fit, x_held = T.standardize(x[fit], x[held])
        model = RidgeCV(alphas=alphas, alpha_per_target=True).fit(x_fit, y[fit])
        pred[held] = np.asarray(model.predict(x_held)).reshape(len(held), y.shape[1])
        chosen.append(np.broadcast_to(np.asarray(model.alpha_, dtype=float), (y.shape[1],)).copy())
    return pred, np.array(chosen)


def bank_rows(rep, v):
    """One view of a representation over the bank's people in order: training, then held out."""
    return np.concatenate([np.asarray(rep[3][v], dtype=np.float64), np.asarray(rep[4][v], dtype=np.float64)])


def as_rep(views, n_train, parent):
    x = np.stack(views)  # (views, people, units), float64
    return ("part", x.shape[2], parent, x[:, :n_train], x[:, n_train:])


def pooled_r2(y, p, rows):
    """The share of y's variance (about its mean on `rows`) that p predicts on `rows`, pooled over columns."""
    yr, pr = y[rows], p[rows]
    return float(1 - ((yr - pr) ** 2).sum() / ((yr - yr.mean(0)) ** 2).sum())


def one_part(target, source, n_train, folds, alphas):
    """target's code (standardized on the training people) predicted from source's: (z, S, U, record)."""
    n = len(target)
    z = standardize_on(target, np.arange(n_train))
    s, chosen = cross_fit_ridge(source, z, folds, alphas)
    u = z - s
    held, every = np.arange(n_train, n), np.arange(n)
    rec = {"r2_held": pooled_r2(z, s, held), "r2_all": pooled_r2(z, s, every),
           "u_share_held": float(((u[held] - u[held].mean(0)) ** 2).sum() / ((z[held] - z[held].mean(0)) ** 2).sum()),
           "gate_p": float(np.max(np.abs(s + u - z))),
           "penalty_low": float(np.mean(chosen == alphas.min())), "penalty_high": float(np.mean(chosen == alphas.max()))}
    return z, s, u, rec


def build_parts(reps, n_train, folds=None, alphas=None, with_extra=True, with_control=True, log=None):
    """S (and U, S_AA) for every pair and view, as representations (core281.read_group reads them like codes), with
    each part's record per seed and view."""
    alphas = ridge_grid() if alphas is None else np.asarray(alphas, dtype=float)
    n = len(bank_rows(reps[labs("R")[0]], 0))
    folds = folds_of(n) if folds is None else folds
    new, record = {}, {"folds_ok": check_folds(folds, n), "S": {}, "SAA": {}}
    for s in SEEDS:
        r, a, a2 = reps[f"Rstop_s{s}"], reps[f"ae512_s{s}"], reps[f"ae512_s{CONTROL_FROM[s]}"]
        views = {"S": [], "U": [], "SAA": []}
        for v, view in enumerate(VIEWS):
            _, sp, up, rec = one_part(bank_rows(r, v), bank_rows(a, v), n_train, folds, alphas)
            views["S"].append(sp)
            views["U"].append(up)
            record["S"][f"s{s}_{view}"] = rec
            if with_control:
                _, sa, _, reca = one_part(bank_rows(a, v), bank_rows(a2, v), n_train, folds, alphas)
                views["SAA"].append(sa)
                record["SAA"][f"s{s}_{view}"] = reca
            if log:
                log(f"parts s{s} {view}: S held-out R2 {rec['r2_held']:.3f}"
                    + (f", S_AA {record['SAA'][f's{s}_{view}']['r2_held']:.3f}" if with_control else ""))
        new[f"shared_s{s}"] = as_rep(views["S"], n_train, f"Rstop_s{s}")
        if with_extra:
            new[f"extra_s{s}"] = as_rep(views["U"], n_train, f"Rstop_s{s}")
        if with_control:
            new[f"aeproj_s{s}"] = as_rep(views["SAA"], n_train, f"ae512_s{s}")
    record["gate_p"] = max(rec["gate_p"] for part in ("S",) for rec in record[part].values())
    return new, record


# --- the statistics and rule A ---------------------------------------------------------------------------------------


def m_of(results, code, nan_ok=False):
    """M over the features of one or more read_group outputs: the point, each seed's (3,) and each resample's (B,).
    Resample b of every group is pooled (the FreeSurfer tables share their resamples)."""
    import core281 as C

    mean = np.nanmean if nan_ok else np.mean
    point = np.concatenate([C.code_stats(res, labs(code))[0] for res in results])
    seeds = np.concatenate([C.code_stats(res, labs(code))[1] for res in results], axis=1)
    boot = np.concatenate([C.code_boot(res, labs(code)) for res in results], axis=1)
    return float(mean(point)), mean(seeds, axis=1), mean(boot, axis=1)


def interval(b):
    lo, hi = np.percentile(np.asarray(b, dtype=float), [2.5, 97.5])
    return [float(lo), float(hi)]


def rule_a(m):
    """m: {code: (point, seeds (3,), resamples (B,))} for R, A and S. L, d, phi, their intervals, d per seed and the
    reading."""
    (pr, sr, br), (pa, sa, ba), (ps, ss, bs) = m["R"], m["A"], m["S"]
    lead, lead_b = pr - pa, br - ba
    d, d_b, d_s = ps - (pr + pa) / 2, bs - (br + ba) / 2, ss - (sr + sa) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        phi_b = (bs - ba) / lead_b
    out = {"L": float(lead), "L_ci": interval(lead_b), "d": float(d), "d_ci": interval(d_b),
           "d_seeds": [float(x) for x in d_s], "phi": float((ps - pa) / lead) if lead != 0 else None,
           "phi_ci": interval(phi_b[np.isfinite(phi_b)]) if np.isfinite(phi_b).any() else None,
           "M": {"R": float(pr), "A": float(pa), "S": float(ps)}}
    out["reading"] = reading(out)
    return out


def reading(r):
    if not r["L_ci"][0] > 0:
        return NO_LEAD
    if r["d_ci"][0] > 0 and all(x > 0 for x in r["d_seeds"]):
        return LAYOUT
    if r["d_ci"][1] < 0 and all(x < 0 for x in r["d_seeds"]):
        return CONTENT
    return SPLIT


def pilot_choice(values, leads, target=REAL_LEAD, within=PILOT_WITHIN):
    """The grid value whose lead is nearest the target, and whether it came within `within`."""
    gaps = [abs(x - target) for x in leads]
    i = int(np.argmin(gaps))
    return values[i], bool(gaps[i] <= within)


def null_passes(readings, own):
    """A kind passes if at least PASS_RIGHT of its draws give its own reading and none gives the other one."""
    other = CONTENT if own == LAYOUT else LAYOUT
    right = sum(r == own for r in readings)
    wrong = sum(r == other for r in readings)
    return {"right": right, "wrong": wrong, "of": len(readings),
            "passes": bool(len(readings) == PASS_OF and right >= PASS_RIGHT and wrong == 0)}
