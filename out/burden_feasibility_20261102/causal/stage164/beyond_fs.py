"""Stage 159 (rules in HANDOFF section 6, written 8 Dec about 14:30, amended about 14:45 before any code ran on data):
at 2 mm, does each code carry marker information beyond FreeSurfer's whole table, and in which regions?

    python beyond_fs.py control OUT.json [--jobs 6]                 PC: the synthetic control (answer known)
    python beyond_fs.py score OUT.json WORK156 --exports DIR --ae20 DIR --ae96 NPZ --floors DIR --stage150 DIR
        --bank DIR --manifest CSV --anchors CSV --freesurfer CSV --demographics CSV --apoe CSV --plasma CSV
        --mmse CSV --tables DIR [--jobs 16]                         cluster, CPU: aggregates only
    python beyond_fs.py rules [--adni SCORE.json] [--control CONTROL.json] [--summary TXT]

Per arm (a code, or the image itself): each column residualized on acquisition and standardized; minus its
cross-fitted prediction from F (ridge on every measure column, then stage 105's kernel readout on F's top 20 components
plus age, sex and APOE4, fitted to the ridge's residual; stage 141's folds); both views side by side, reduced to their
top K directions, L (codes; amendment (c'): each crop's L_r is instead its top K cross-view canonical directions,
and the image is read through part B). Per marker: stage 147's partial R2 of L given the strong base (F's top 10 components, acquisition,
age, sex, APOE4 and the marker's own cross-fitted prediction from F), Freedman-Lane permutations, Benjamini-Hochberg
over the ten markers, and stage 147's spike-in power. Part B: the same per crop of stage 156's ANAT set, marginally
and given every other crop. Run with PYTHONPATH=<stage159>[:<stage90>]:out/burden_feasibility_20261102:
out/regional_pilot_20261028/shim:. from the repo root.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import code_to_code as T  # noqa: E402
import leftover_tests as L  # noqa: E402
import name_content as N  # noqa: E402

VIEWS = ("T1", "FLAIR")
SEEDS = (42, 1, 2)
SYN_SEEDS = tuple(range(66, 76))
K, K_DESCRIBED = 5, (3, 10)
KERNEL_PCS, BASE_PCS = 20, 10
PERMS = 2000
Q, CARRIED, KEEP_COLUMN = 0.05, 2, 0.95
MARKERS = ("ptau217", "ab42_40", "nfl", "gfap", "csf_abeta42", "csf_tau", "csf_ptau", "csf_ptau_abeta42",
           "tau_entorhinal", "tau_meta_temporal")
CONTEXT = ("mmse", "adas13", "cdrsb", "diagnosis")
# stage 147's score.json, targets[t]["n"] on the 3 mm exports' 1,552 subjects (aggregates)
REF147 = {"ptau217": 607, "ab42_40": 607, "nfl": 607, "gfap": 607, "csf_abeta42": 292, "csf_tau": 291,
          "csf_ptau": 288, "csf_ptau_abeta42": 287, "tau_entorhinal": 634, "tau_meta_temporal": 634}
SUBJECTS156 = 1019
MIN_COLUMNS = 128  # the 8 Dec 15:50 guard: F must keep at least half of the table's 255 measure columns
TOLERANCE = 1e-6
MIN_ROWS = 50
SEED = 159
ARMS = ("C20", "AE20", "FLOOR")  # amendment (c'): the image is read through part B
CCA_REG = 0.1
DESCRIBED_ARMS = ("C32", "C64", "AE96", "IMGWHOLE")
FS_TOP = ("brain", "ventricle", "thickness", "lr", "sulcal")  # the synthetic control's "volumes"
SYN_EFFECT = 0.35  # m_brain's
SYN_OWN_R2 = 0.05  # amendment (a): m_burden's true partial R2 given F
SYN_MARKERS = ("m_burden", "m_brain", "m_null")
SYN_NEED = 8  # of the ten M10 codes
STAGE145 = HERE.parent / "stage145"
CAUSAL = HERE.parent
M10 = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100_s{}.npz"


# --- the readout from F, the content and the tests ---------------------------------------------------------------------


def standardized(x):
    x = np.asarray(x, np.float64)
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 1e-12, sd, 1.0)


def predict_from(fs, extra, y, folds):
    """y's cross-fitted prediction from F: per fold, ridge on every column of fs, then stage 105's kernel readout
    (LooKernel) on fs's top KERNEL_PCS components (fitted on the fold's fitting rows) plus extra, for the ridge's
    residual."""
    import panel_check
    from sklearn.linear_model import RidgeCV

    y = np.asarray(y, np.float64)
    flat = y.ndim == 1
    y = y.reshape(len(y), -1)
    extra = np.asarray(extra, np.float64).reshape(len(y), -1)
    pred = np.zeros(y.shape)
    for held in folds:
        fit = np.setdiff1d(np.arange(len(y)), held)
        mean, sd = fs[fit].mean(0), fs[fit].std(0)
        sd[sd < 1e-8] = 1.0
        xf, xh = (fs[fit] - mean) / sd, (fs[held] - mean) / sd
        ridge = RidgeCV(alphas=N.ALPHAS, alpha_per_target=True).fit(xf, y[fit])
        lin_f = np.asarray(ridge.predict(xf)).reshape(len(fit), -1)
        lin_h = np.asarray(ridge.predict(xh)).reshape(len(held), -1)
        _, _, vt = np.linalg.svd(xf - xf.mean(0), full_matrices=False)
        k = min(KERNEL_PCS, vt.shape[0])
        kf = np.column_stack([xf @ vt[:k].T, extra[fit]])
        kh = np.column_stack([xh @ vt[:k].T, extra[held]])
        kernel = panel_check.LooKernel(kf, kh)
        resid = y[fit] - lin_f
        pred[held] = lin_h + np.column_stack([kernel.predict(resid[:, [j]])[0][:, 0] for j in range(y.shape[1])])
    return pred[:, 0] if flat else pred


def content(views, fs, extra, folds, ks=(K,) + K_DESCRIBED):
    """views: {view: (n, d)} already residualized on acquisition. L per K (scores, share of the content), and per
    view the share of the code's variance beyond F."""
    parts, beyond = [], {}
    for view, y in views.items():
        y = standardized(y)
        p = predict_from(fs, extra, y, folds)
        parts.append(y - p)
        beyond[view] = 1.0 - T.pooled(y, p)
    both = np.concatenate(parts, axis=1)
    return {k: L.top_scores(both, k) for k in ks}, beyond


def leak(l, fs, extra, folds):
    """How much of L F predicts: the pooled cross-fitted R2 over L's standardized directions."""
    lz = standardized(l)
    return T.pooled(lz, predict_from(fs, extra, lz, folds))


def residualizer(base):
    """Projection off an intercept and the base, dropping numerically dependent columns (one-hots with an
    intercept)."""
    q, r = np.linalg.qr(np.column_stack([np.ones(len(base)), base]))
    d = np.abs(np.diag(r))
    q = q[:, d > 1e-9 * d.max()]
    return lambda m: m - q @ (q.T @ m)


def linear_test(y, base, l, perms=PERMS, rng=None):
    """Stage 147's linear_test with a rank-trimmed residualizer."""
    rng = rng or np.random.default_rng(SEED)
    res = residualizer(base)
    ry, rl = res(y[:, None])[:, 0], res(l)
    pinv = np.linalg.pinv(rl)
    obs = float(L.statistic(res, pinv, rl, ry[:, None])[0])
    idx = np.stack([rng.permutation(len(y)) for _ in range(perms)], axis=1)
    null = L.statistic(res, pinv, rl, ry[idx])
    return {"partial_r2": obs, "p": float((1 + (null >= obs).sum()) / (perms + 1)), "n": int(len(y))}


def power(y, base, l, levels=L.LEVELS, draws=L.SPIKE_DRAWS, perms=L.SPIKE_PERMS, rng=None):
    """Stage 147's spike-in with the rank-trimmed residualizer."""
    rng = rng or np.random.default_rng(SEED + 1)
    res = residualizer(base)
    ry, rl = res(y[:, None])[:, 0], res(l)
    pinv = np.linalg.pinv(rl)
    out = {}
    for level in levels:
        hits = 0
        for _ in range(draws):
            w = rng.normal(size=l.shape[1])
            z = rl @ (w / np.linalg.norm(w))
            noise = ry[rng.permutation(len(ry))]
            c = np.sqrt(level / (1 - level) * noise.var() / z.var())
            target = noise + c * z
            obs = L.statistic(res, pinv, rl, target[:, None])[0]
            idx = np.stack([rng.permutation(len(y)) for _ in range(perms)], axis=1)
            null = L.statistic(res, pinv, rl, res(target[:, None])[:, 0][idx])
            hits += (1 + (null >= obs).sum()) / (perms + 1) < L.ALPHA
        out[str(level)] = hits / draws
    detected = [lv for lv in levels if out[str(lv)] >= L.POWER]
    return {"power": out, "mde": min(detected) if detected else None}


class Problem:
    """Everything shared by the arms: F (measure columns, standardized), extra (age, sex, APOE4), acquisition, the
    subjects' targets, and per target its rows and bases (cached)."""

    def __init__(self, fs, extra, acq, targets):
        self.fs, self.extra, self.acq = fs, np.asarray(extra, np.float64).reshape(len(fs), -1), acq
        self.n = len(fs)
        self.folds = T.fold_list(self.n)
        self.pcs10 = L.top_scores(fs, min(BASE_PCS, fs.shape[1]))[0]
        self.targets = targets  # name -> (n,) with nan where missing
        self._bases = {}

    def rows(self, target):
        return np.flatnonzero(np.isfinite(self.targets[target]))

    def base(self, target, kind="strong"):
        key = (target, kind)
        if key not in self._bases:
            r = self.rows(target)
            parts = [self.pcs10[r], self.acq[r], self.extra[r]]
            if kind == "strong":
                y = self.targets[target][r]
                parts.append(predict_from(self.fs[r], self.extra[r], y, T.fold_list(len(r)))[:, None])
            self._bases[key] = np.column_stack(parts)
        return self._bases[key]

    def warm(self, names):
        for t in names:
            if len(self.rows(t)) >= MIN_ROWS:
                self.base(t)
                self.base(t, "weak")


def cell(problem, l, names, spike=True, kind="strong", extra_base=None, perms=PERMS):
    """Per target: the partial R2 of l given the base, its p, BH's q across `names`, and (spike) the MDE."""
    rng = np.random.default_rng(SEED)
    out = {}
    for t in names:
        r = problem.rows(t)
        if len(r) < MIN_ROWS:
            out[t] = None
            continue
        y = problem.targets[t][r]
        base = problem.base(t, kind)
        if extra_base is not None:
            base = np.column_stack([base, extra_base[r]])
        res = linear_test(y, base, l[r], perms, rng)
        if spike:
            res.update(power(y, base, l[r]))
        out[t] = res
    tested = [t for t in names if out[t]]
    for t, q in zip(tested, L.bh([out[t]["p"] for t in tested])):
        out[t]["q"] = q
    return out


def arm_seed(problem, label, views, markers, context, spike=True, described=True):
    """One code (or the image) through part A: L, the leak, the ruled cell and the described ones."""
    ls, beyond = content(views, problem.fs, problem.extra, problem.folds)
    l = ls[K][0]
    rec = {"label": label, "beyond_f": beyond, "l_share": ls[K][1], "leak": leak(l, problem.fs, problem.extra,
                                                                                  problem.folds),
           "markers": cell(problem, l, markers, spike)}
    if described:
        rec["described"] = {f"K={k}": cell(problem, ls[k][0], markers, False) for k in K_DESCRIBED}
        rec["described"]["weak base"] = cell(problem, l, markers, False, kind="weak")
        if context:
            rec["described"]["context"] = cell(problem, l, context, False)
    print(f"{label}: beyond F {beyond}, leak {rec['leak']:.3f}, associated "
          f"{[t for t, r in rec['markers'].items() if r and r['q'] < Q]}", flush=True)
    return rec, l


# --- the verdicts --------------------------------------------------------------------------------------------------


def associated(rec, t):
    r = rec["markers"].get(t)
    return bool(r) and r["q"] < Q


def carried_by(records, markers, need):
    return [t for t in markers if sum(associated(rec, t) for rec in records) >= need]


def median_mde(records, markers):
    """Median over markers (and seeds) of the MDE; a marker with no detectable level counts as 1."""
    vals = [(rec["markers"][t] or {}).get("mde") for rec in records for t in markers if rec["markers"].get(t)]
    vals = [1.0 if v is None else v for v in vals]
    return float(np.median(vals)) if vals else None


def mean_r2(records, markers):
    per = [np.mean([rec["markers"][t]["partial_r2"] for t in markers if rec["markers"].get(t)]) for rec in records]
    return float(np.mean(per)) if per else None


def verdict_p(b, markers):
    """Amendment (c'): from part B's ANAT marginal cells {marker: {crop: cell}}. The image carries a marker if at least
    one crop is associated with it (BH across crops x markers, done in part_b)."""
    marginal = (b or {}).get("marginal", {})
    carried = [t for t in markers if any(c["q"] < Q for c in marginal.get(t, {}).values())]
    if carried:
        return "it does", carried
    mdes = [1.0 if c.get("mde") is None else c["mde"] for t in markers for c in marginal.get(t, {}).values()
            if "mde" in c]
    if mdes and float(np.median(mdes)) <= L.MDE_OK:
        return "none, to within the measured power", []
    poor = sorted({t for t in markers for c in marginal.get(t, {}).values()
                   if "mde" in c and (c["mde"] or 1.0) > L.MDE_POOR})
    return "none found, underpowered (MDE over .05: " + ", ".join(poor) + ")", []


def verdict_h(c20, floor, markers):
    carried = carried_by(c20, markers, CARRIED)
    floor_carried = carried_by(floor, markers, CARRIED) if floor else []
    own = [t for t in carried if t not in floor_carried]
    if own:
        return "it does", own
    mde = median_mde(c20, markers)
    if not carried and mde is not None and mde <= L.MDE_OK:
        return "it does not", []
    return "unresolved", []


def verdict_v(c20, ae20, markers):
    n_c, n_a = len(carried_by(c20, markers, CARRIED)), len(carried_by(ae20, markers, CARRIED))
    m_c, m_a = mean_r2(c20, markers), mean_r2(ae20, markers)
    if n_c == 0 and n_a == 0:
        return "neither", (n_c, n_a, m_c, m_a)
    if n_c >= max(2, 2 * n_a) and m_c >= 2 * m_a:
        return "contrastive-specific", (n_c, n_a, m_c, m_a)
    if n_c >= 1 and n_a >= 0.75 * n_c and m_a >= 0.75 * m_c:
        return "not specific", (n_c, n_a, m_c, m_a)
    return "partly", (n_c, n_a, m_c, m_a)


def verdict_g(marginal, own):
    """marginal, own: {crop: q} for one marker."""
    regions = [c for c, q in own.items() if q < Q]
    if regions:
        return "regional", regions
    if any(q < Q for q in marginal.values()):
        return "diffuse", []
    return "absent", []


# --- part B: regions ---------------------------------------------------------------------------------------------


def cross_view(a, b, k=K, reg=CCA_REG):
    """Amendment (c'): the top k canonical directions shared by the two views' contents (regularized CCA: each view's
    covariance plus reg x its mean variance on the diagonal; no label); the score is the mean of the two views'
    canonical variates."""
    a, b = a - a.mean(0), b - b.mean(0)
    n = len(a)

    def inv_sqrt(c):
        c = c + reg * np.trace(c) / len(c) * np.eye(len(c))
        w, v = np.linalg.eigh((c + c.T) / 2)
        return (v / np.sqrt(w)) @ v.T

    wa, wb = inv_sqrt(a.T @ a / n), inv_sqrt(b.T @ b / n)
    u, corr, vt = np.linalg.svd(wa @ (a.T @ b / n) @ wb)
    return (a @ wa @ u[:, :k] + b @ wb @ vt[:k].T) / 2, corr[:k]


def crop_ls(problem, crops):
    """Per crop: L_r, the top K cross-view canonical directions of its content beyond F (amendment (c'); views
    already residualized on acquisition)."""
    out = {}
    for c, views in crops.items():
        parts = []
        for v in VIEWS:
            y = standardized(views[v])
            parts.append(y - predict_from(problem.fs, problem.extra, y, problem.folds))
        out[c] = cross_view(parts[0], parts[1])[0]
    return out


def part_b(problem, crop_l, markers, arms_l=None, spike=False):
    """Marginal tests per crop and marker (BH across crops x markers); then (amendment (d), hierarchical) the own
    test, given every other crop, only on the cells associated marginally, with BH across those cells; rule G per
    marker; and (described) how much of each regional pair's marker direction each arm's L predicts."""
    import adni_anchors as A

    rng = np.random.default_rng(SEED + 2)
    names = list(crop_l)
    raw = {"marginal": {}, "own": {}}
    for t in markers:
        r = problem.rows(t)
        if len(r) < MIN_ROWS:
            continue
        y = problem.targets[t][r]
        base = problem.base(t)
        for c in names:
            raw["marginal"][(t, c)] = linear_test(y, base, crop_l[c][r], PERMS, rng)
            if spike:
                raw["marginal"][(t, c)].update(power(y, base, crop_l[c][r]))
    out = {"marginal": {}, "own": {}, "rule_g": {}, "held": {}}
    keys = list(raw["marginal"])
    for k, q in zip(keys, L.bh([raw["marginal"][k]["p"] for k in keys])):
        raw["marginal"][k]["q"] = q
        out["marginal"].setdefault(k[0], {})[k[1]] = raw["marginal"][k]
    for t, c in [k for k in keys if raw["marginal"][k]["q"] < Q]:
        r = problem.rows(t)
        others = np.concatenate([crop_l[o] for o in names if o != c], axis=1)
        raw["own"][(t, c)] = linear_test(problem.targets[t][r], np.column_stack([problem.base(t), others[r]]),
                                         crop_l[c][r], PERMS, rng)
    own_keys = list(raw["own"])
    for k, q in zip(own_keys, L.bh([raw["own"][k]["p"] for k in own_keys]) if own_keys else []):
        raw["own"][k]["q"] = q
        out["own"].setdefault(k[0], {})[k[1]] = raw["own"][k]
    for t in out["marginal"]:
        verdict, regions = verdict_g({c: v["q"] for c, v in out["marginal"][t].items()},
                                     {c: v["q"] for c, v in out["own"].get(t, {}).items()})
        out["rule_g"][t] = {"verdict": verdict, "regions": regions}
        if arms_l and regions:
            r = problem.rows(t)
            y = problem.targets[t][r]
            for c in regions:
                direction = np.zeros(len(r))
                lr = crop_l[c][r]
                for held in T.fold_list(len(r)):
                    fit = np.setdiff1d(np.arange(len(r)), held)
                    x = np.column_stack([np.ones(len(fit)), lr[fit]])
                    b = np.linalg.lstsq(x, y[fit], rcond=None)[0]
                    direction[held] = np.column_stack([np.ones(len(held)), lr[held]]) @ b
                held_r2 = {}
                for label, l in arms_l.items():
                    pred = np.zeros(len(r))
                    for held in T.fold_list(len(r)):
                        fit = np.setdiff1d(np.arange(len(r)), held)
                        pred[held] = A.predict(l[r][fit], l[r][held], direction[fit, None])["kernel"][:, 0]
                    held_r2[label] = T.pooled(direction[:, None], pred[:, None])
                out["held"].setdefault(t, {})[c] = held_r2
    return out


# --- the synthetic control (PC) -----------------------------------------------------------------------------------


def synthetic_markers(z, names, fs):
    """Amendment (a): m_burden on burden's own part (burden minus its cross-fitted prediction from F, standardized),
    at a true partial R2 of SYN_OWN_R2 given F; m_brain and m_null as written."""
    rng = np.random.default_rng(SEED)
    s = standardized(z)
    n = len(z)
    burden = s[:, names.index("burden")]
    own = standardized(burden - predict_from(fs, np.zeros((n, 0)), burden, T.fold_list(n)))
    c = np.sqrt(SYN_OWN_R2 / (1 - SYN_OWN_R2))
    return {"m_burden": c * own + rng.standard_normal(n),
            "m_brain": SYN_EFFECT * s[:, names.index("brain")] + rng.standard_normal(n),
            "m_null": rng.standard_normal(n)}


def synthetic_image():
    """Each view's top 64 components of the whole volume (stage 137's crop_features, every voxel as the mask), on the
    bank's test subjects; cached in this directory (synthetic, not ADNI)."""
    import crop_gate as G

    path = HERE / "synthetic_image.npz"
    if not path.exists():
        shape = np.load(G.BANK / f"test_{G.VIEWS['T1']}.npy", mmap_mode="r").shape[1:]
        whole = np.ones(shape, bool)
        np.savez(path, **{v: G.crop_features(G.VIEWS[v], whole, "test") for v in VIEWS})
    d = np.load(path)
    return {v: d[v] for v in VIEWS}


def synthetic_problem():
    import crop_gate as G
    import factor_map as F

    z = F.factors("test")
    names = list(G.NAMES)
    fs = standardized(z[:, [names.index(f) for f in FS_TOP]])
    markers = synthetic_markers(z, names, fs)
    return Problem(fs, np.zeros((len(z), 0)), np.zeros((len(z), 0)), markers), z


def control_task(label, views, z_check=None):
    problem, z = synthetic_problem()
    if z_check is not None and not np.allclose(z_check, z, atol=1e-3):
        raise ValueError(f"{label}: its factors are not the bank's test subjects in order")
    problem.warm(SYN_MARKERS)
    rec, l = arm_seed(problem, label, views, SYN_MARKERS, (), spike=False, described=False)
    return rec


def control(out, jobs):
    from joblib import Parallel, delayed

    tasks = []
    for s in SYN_SEEDS:
        b = np.load(CAUSAL / M10.format(s), allow_pickle=True)
        tasks.append((f"M10 s{s}", {"T1": b["emb_view1"], "FLAIR": b["emb_view2"]},
                      np.asarray(b["z_content"], np.float64)))
    pcs = np.load(STAGE145 / "crop_pcs.npz")
    crops = {c: {v: pcs[f"{c}_{v}"] for v in VIEWS} for c in ("V", "L", "T", "C")}
    # amendment (c'): the image is read through part B; the whole volume is described (IMGWHOLE)
    tasks.append(("IMGWHOLE", synthetic_image(), None))
    recs = Parallel(n_jobs=jobs, backend="loky")(delayed(control_task)(*t) for t in tasks)
    problem, _ = synthetic_problem()
    b = part_b(problem, crop_ls(problem, crops), SYN_MARKERS)
    report = {"stage": 159, "codes": recs, "part_b": jsonable(b), "control": control_verdict(recs, b)}
    Path(out).write_text(json.dumps(report, indent=1))
    print("CONTROL", report["control"], flush=True)
    return report


def control_verdict(recs, b):
    m10 = [r for r in recs if r["label"].startswith("M10")]
    count = {t: sum(associated(r, t) for r in m10) for t in SYN_MARKERS}
    img_hit = {t: t in verdict_p(b, SYN_MARKERS)[1] for t in SYN_MARKERS}  # amendment (c'): any crop, marginally
    g = (b.get("rule_g") or {}).get("m_burden", {})
    checks = {"m_burden in >= 8 of 10 M10 and in the image (a crop, marginally)":
              count["m_burden"] >= SYN_NEED and img_hit["m_burden"],
              "m_brain in <= 1 of 10 and in no crop": count["m_brain"] <= 1 and not img_hit["m_brain"],
              "m_null in <= 1 of 10": count["m_null"] <= 1,
              "m_burden regional with L among its regions": g.get("verdict") == "regional"
              and "L" in g.get("regions", [])}
    return {"passes": all(checks.values()), "checks": checks, "m10_counts": count, "img": img_hit}


def jsonable(x):
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else "|".join(map(str, k))): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# --- ADNI (cluster) -------------------------------------------------------------------------------------------------


def whole_table(raw, cols, same_visit):
    """The kept whole-table columns (finite in at least KEEP_COLUMN of `same_visit`, which since the 8 Dec 15:50
    amendment is stage 156's 1,019 subjects: UCSF's QC blanks whole families for about a quarter of the 1,375, so no
    column reached the line there) and
    each subject's transformed row (nan where missing): CV, SV, SA logged, TA as measured, ST128SV log(1 + x), ICV
    logged."""
    import shared_measures as SM

    codes = [c for c, _ in cols]
    have = [s for s in same_visit if s in raw]
    kept = [c for c in codes if np.mean([np.isfinite(raw[s][1].get(c, np.nan)) for s in have]) >= KEEP_COLUMN]
    family = dict(cols)

    def value(s, c):
        x = raw[s][1].get(c, np.nan)
        if not np.isfinite(x):
            return np.nan
        if c == "ST128SV":
            return np.log1p(x)
        return x if family[c] == "TA" else np.log(x)

    rows = {s: np.array([np.log(raw[s][0])] + [value(s, c) for c in kept]) for s in have}
    return [SM.ICV] + kept, rows


def adni_inputs(a, work156):
    """The arms' codes, F, extra, acquisition, targets, crops, on the kept subjects; with the replicas and counts."""
    import added_value as V
    import adni_anchors as A
    import adni_audit as AU
    import biomarker_graph as BG
    import more_labels as ML
    import region_adni as RA
    import shared_measures as SM

    codes = {f"C20_s{s}": f"{a.exports}/{RA.EXPORT.format(s)}.npz" for s in SEEDS}
    for s in SEEDS:
        p = Path(a.ae20) / f"ae96_u20_s{s}" / "trained.npz"
        t = Path(a.ae20) / f"ae96_u20_s{s}" / "training.json"
        if p.exists() and t.exists() and all(json.loads(t.read_text())["views"][v]["stopped"] == "patience"
                                             for v in ("t1", "flair")):
            codes[f"AE20_s{s}"] = str(p)
    for s in SEEDS:
        p = Path(a.floors) / f"{RA.EXPORT.format(s)}.npz"
        if p.exists():
            codes[f"FLOOR_s{s}"] = str(p)
    if not any(k.startswith("FLOOR") for k in codes):
        for s in SEEDS:
            p = Path(a.ae20) / f"ae96_u20_s{s}" / "untrained.npz"
            if p.exists():
                codes[f"FLOOR_s{s}"] = str(p)
    codes["AE96_s0"] = a.ae96
    for fam, pattern in RA.WIDER.items():
        for s in SEEDS:
            p = Path(a.stage150) / f"{pattern.format(s)}.npz"
            if p.exists():
                codes[f"{fam}_s{s}"] = str(p)
    reps, (ids_tr, ids_he) = A.representations(codes, {}, [], a.bank)
    all_ids = np.concatenate([ids_tr, ids_he]).astype(str)
    # stage 156's subjects, rebuilt as its prepare() built them
    _, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    lobes = RA.lobe_codes(json.loads((HERE / "measure_names.json").read_text()))
    info, _ = AU.subjects(a.manifest, a.anchors)
    present = [s for s in all_ids if s in info]
    lab = AU.label_codes(info, present)
    acq_of = dict(zip(present, np.concatenate([AU.one_hot(*lab[k]) for k in N.ACQUISITION], 1)))
    s156 = [s for s in all_ids if s in near and s in raw and s in acq_of
            and np.isfinite(RA.measure_row(raw[s][0], raw[s][1], lobes)).all()]
    at = {s: i for i, s in enumerate(all_ids)}
    cache = np.load(Path(work156) / "inputs.npz")
    replicas = {"stage156_subjects": len(s156), "stage156_subjects_ok": len(s156) == SUBJECTS156}
    rows156 = np.array([at[s] for s in s156])
    gap = 0.0
    for s in SEEDS:
        mine = np.concatenate([np.asarray(reps[f"C20_s{s}"][3]), np.asarray(reps[f"C20_s{s}"][4])], axis=1)[:, rows156]
        gap = max(gap, float(np.abs(mine - cache[f"code__C20_s{s}"]).max()))
    replicas["stage156_rows_max_diff"] = gap
    replicas["stage156_rows_ok"] = gap <= TOLERANCE
    # targets
    clinical, _ = V.clinical(a.anchors, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    main = BG.main_subjects(a.anchors, a.manifest)
    more, _ = ML.targets(a.tables, main)
    values = {s: {**clinical.get(s, {}), **more.get(s, {})} for s in set(clinical) | set(more)}
    counts = {t: sum(t in values.get(s, {}) for s in all_ids) for t in MARKERS}
    replicas["marker_counts"] = counts
    replicas["marker_counts_ok"] = counts == REF147
    # F on stage 156's subjects that have every kept column and the covariates
    names, table = whole_table(raw, cols, s156)  # amendment 8 Dec 15:50: the line is read on stage 156's subjects
    replicas["columns_kept"] = len(names) - 1
    replicas["columns_ok"] = len(names) - 1 >= MIN_COLUMNS
    keep = [i for i, s in enumerate(s156) if np.isfinite(table[s]).all()
            and all(k in values.get(s, {}) for k in ("age", "male", "apoe4"))]
    subjects = [s156[i] for i in keep]
    acq = np.array([acq_of[s] for s in subjects], np.float64)
    acq_cache_diff = float(np.abs(acq - cache["acq"][keep]).max())
    fs = standardized(RA.residualized(np.array([table[s] for s in subjects]), acq))
    extra = standardized(np.array([[values[s][k] for k in ("age", "male", "apoe4")] for s in subjects]))
    targets = {t: np.array([values.get(s, {}).get(t, np.nan) for s in subjects], np.float64)
               for t in MARKERS + CONTEXT}
    rows = np.array([at[s] for s in subjects])

    def arm_views(label):
        both = np.concatenate([np.asarray(reps[label][3]), np.asarray(reps[label][4])], axis=1)[:, rows]
        return {v: RA.residualized(both[i].astype(np.float64), acq) for i, v in enumerate(VIEWS)}

    labels = sorted(k for k in reps if k != "image") + ["image"]
    views = {("IMGWHOLE_s0" if k == "image" else k): arm_views(k) for k in labels}
    feats = {k[6:]: cache[k][keep] for k in cache.files if k.startswith("feat__")}
    crops = {}
    for c in RA.set_crops("ANAT", feats) + RA.set_crops("GEO8", feats):
        crops[c] = {v: RA.residualized(feats[f"{c}_{v}"], acq) for v in VIEWS}
    facts = {"subjects": {"bank": len(all_ids), "stage156": len(s156), "kept": len(subjects),
                          "train": int(sum(at[s] < len(ids_tr) for s in subjects))},
             "columns": {"kept": len(names), "freesurfer_codes": len(cols)}, "acq_columns": acq.shape[1],
             "acq_cache_max_diff": acq_cache_diff, "arms": sorted(views),
             "targets_present": {t: int(np.isfinite(v).sum()) for t, v in targets.items()},
             "anat": RA.set_crops("ANAT", feats), "geo8": RA.set_crops("GEO8", feats)}
    return Problem(fs, extra, acq, targets), views, crops, replicas, facts


def adni_task(problem, label, views):
    family = label.rsplit("_s", 1)[0]
    rec, l = arm_seed(problem, label, views, MARKERS, CONTEXT, spike=family in ARMS)
    rec["family"] = family
    return rec, l


def score(out, work156, a, jobs):
    from joblib import Parallel, delayed

    problem, views, crops, replicas, facts = adni_inputs(a, work156)
    print(f"subjects {facts['subjects']}, columns {facts['columns']}, replicas {replicas}", flush=True)
    report = {"stage": 159, "replicas": replicas, "facts": facts}
    if not (replicas["stage156_rows_ok"] and replicas["marker_counts_ok"] and replicas["columns_ok"]):
        report["stopped"] = "a replica or the column guard fails: part A is not read"
        Path(out).write_text(json.dumps(jsonable(report), indent=1))
        print("REPLICA FAILS", flush=True)
        return
    problem.warm(MARKERS + CONTEXT)
    results = Parallel(n_jobs=jobs, backend="loky")(
        delayed(adni_task)(problem, label, v) for label, v in views.items())
    recs = [r for r, _ in results]
    ls = {r["label"]: l for r, l in results}
    report["codes"] = recs
    # amendment (c'): part B for all ten markers; rule P reads its ANAT marginal cells
    anat = {c: v for c, v in crops.items() if c in facts["anat"]}
    geo = {c: v for c, v in crops.items() if c in facts["geo8"]}
    arms_l = {k: v for k, v in ls.items() if k.split("_s")[0] in ARMS}
    b_anat = part_b(problem, crop_ls(problem, anat), MARKERS, arms_l, spike=True)
    print("part B ANAT done", flush=True)
    report["part_b"] = {"ANAT": jsonable(b_anat), "GEO8": jsonable(part_b(problem, crop_ls(problem, geo), MARKERS))}
    report["verdicts"] = verdicts(recs, b_anat)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(jsonable(report), indent=1))
    print("SCORE", out, flush=True)


def by_family(recs, family):
    return [r for r in recs if r.get("family") == family]


def verdicts(recs, b_anat):
    c20, ae20, floor = (by_family(recs, f) for f in ARMS)
    p, p_carried = verdict_p(b_anat, MARKERS)
    h, h_own = verdict_h(c20, floor, MARKERS)
    out = {"P": {"verdict": p, "carried": p_carried},
           "H": {"verdict": h, "own": h_own, "carried_any": carried_by(c20, MARKERS, CARRIED),
                 "floor_carried": carried_by(floor, MARKERS, CARRIED) if floor else []},
           "seeds": {"C20": len(c20), "AE20": len(ae20), "FLOOR": len(floor)}}
    if len(ae20) >= 2:
        v, numbers = verdict_v(c20, ae20, MARKERS)
        out["V"] = {"verdict": v, "n_c": numbers[0], "n_a": numbers[1], "m_c": numbers[2], "m_a": numbers[3]}
    else:
        out["V"] = {"verdict": f"described only ({len(ae20)} AE20 seeds meet precondition C)"}
    return out


# --- the rules (PC) -----------------------------------------------------------------------------------------------


def fmt(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def code_table(recs, markers, lines):
    lines.append("   partial R2 (q) per marker; * associated; MDE in brackets")
    lines.append("   " + "code".ljust(12) + "".join(t[:14].rjust(21) for t in markers) + "   leak  beyond F (T1/FLAIR)")
    for r in recs:
        cells = []
        for t in markers:
            c = r["markers"].get(t)
            if not c:
                cells.append("–".rjust(21))
                continue
            star = "*" if c.get("q", 1) < Q else " "
            mde = c.get("mde")
            mde_s = "" if "mde" not in c else f"[{'>.05' if mde is None else f'{mde:.2f}'}]"
            cells.append(f"{c['partial_r2']:.3f}({c['q']:.2f}){star}{mde_s}".rjust(21))
        bf = r.get("beyond_f", {})
        lines.append("   " + r["label"][:12].ljust(12) + "".join(cells)
                     + f"   {r['leak']:.3f}  {fmt(bf.get('T1'), 2)}/{fmt(bf.get('FLAIR'), 2)}")


def control_lines(c):
    lines = ["== The synthetic control (stage 149's M10 codes and stage 137's crops; F = brain, ventricle, thickness, "
             "lr, sulcal) =="]
    if c is None:
        return lines + ["   not run yet"]
    v = c["control"]
    lines.append(f"   the control {'PASSES' if v['passes'] else 'FAILS'}")
    for name, ok in v["checks"].items():
        lines.append(f"   {'ok ' if ok else 'NO '} {name}")
    lines.append(f"   M10 counts {v['m10_counts']}; the image (any crop, marginally) {v['img']}")
    code_table(c["codes"], SYN_MARKERS, lines)
    g = c["part_b"].get("rule_g", {})
    for t, gv in g.items():
        own = c["part_b"]["own"].get(t, {})
        marg = c["part_b"]["marginal"].get(t, {})
        lines.append(f"   part B {t}: {gv['verdict']} {gv['regions']}; marginal q "
                     + ", ".join(f"{k} {fmt(x['q'], 3)}" for k, x in marg.items()) + "; own q "
                     + ", ".join(f"{k} {fmt(x['q'], 3)}" for k, x in own.items()))
    return lines


def adni_lines(s):
    lines = ["== ADNI at 2 mm =="]
    if s is None:
        return lines + ["   not run yet"]
    lines.append(f"   replicas: {s['replicas']}")
    lines.append(f"   facts: {json.dumps(s['facts'].get('subjects'))}, columns {s['facts'].get('columns')}")
    if "stopped" in s:
        return lines + [f"   {s['stopped']}"]
    v = s["verdicts"]
    lines.append(f"   rule P (the image beyond FreeSurfer): {v['P']['verdict']} {v['P']['carried']}")
    lines.append(f"   rule H (the contrastive code beyond FreeSurfer): {v['H']['verdict']} {v['H']['own']}"
                 f" (C20 carries {v['H']['carried_any']}; FLOOR carries {v['H']['floor_carried']})")
    if v["P"]["verdict"] != "it does":
        lines.append("   (P is not 'it does': no code can carry what the image does not show)")
    vv = v["V"]
    extra = "" if "n_c" not in vv else (f" (n C20 {vv['n_c']}, AE20 {vv['n_a']}; mean partial R2 "
                                        f"{fmt(vv['m_c'], 4)} vs {fmt(vv['m_a'], 4)})")
    lines.append(f"   rule V (contrastive against the autoencoder): {vv['verdict']}{extra}")
    lines.append(f"   seeds: {v['seeds']}")
    code_table(s["codes"], MARKERS, lines)
    for name in ("ANAT", "GEO8"):
        b = (s.get("part_b") or {}).get(name)
        if not b:
            continue
        lines.append(f"   part B, {name}{' (rule G)' if name == 'ANAT' else ' (described)'}:")
        for t, gv in b["rule_g"].items():
            lines.append(f"     {t}: {gv['verdict']} {gv['regions']}")
            lines.append("       marginal partial R2 (q): " + ", ".join(
                f"{c} {x['partial_r2']:.3f} ({x['q']:.2f})" for c, x in b["marginal"][t].items()))
            lines.append("       own partial R2 (q), marginal cells only: " + (", ".join(
                f"{c} {x['partial_r2']:.3f} ({x['q']:.2f})" for c, x in b["own"].get(t, {}).items()) or "none tested"))
            for c, held in (b.get("held") or {}).get(t, {}).items():
                lines.append(f"       {c}'s marker direction held by: " + ", ".join(
                    f"{k} {x:.2f}" for k, x in sorted(held.items())))
    return lines


def rules(adni=None, control_path=None, summary=None):
    c = json.loads(Path(control_path).read_text()) if control_path and Path(control_path).exists() else None
    s = json.loads(Path(adni).read_text()) if adni and Path(adni).exists() else None
    lines = ["Stage 159: marker information beyond FreeSurfer's whole table at 2 mm (rules in HANDOFF section 6)", ""]
    lines += control_lines(c) + [""] + adni_lines(s)
    text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text)
    return lines


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("control")
    c.add_argument("out")
    c.add_argument("--jobs", type=int, default=6)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("work156")
    for k in ("exports", "ae20", "ae96", "floors", "stage150", "bank", "manifest", "anchors", "freesurfer",
              "demographics", "apoe", "plasma", "mmse", "tables"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("--adni")
    r.add_argument("--control")
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "control":
        control(a.out, a.jobs)
    elif a.cmd == "score":
        score(a.out, a.work156, a, a.jobs)
    else:
        rules(a.adni, a.control, a.summary)


if __name__ == "__main__":
    main()
