"""Stage 287 (rules in causal/stage287/NOTES.md, written 21 Dec 2026 before this code or any result): what R_stop's code
holds that ae512's does not, and where in the brain it sits. Shared by the noise check (sim287.py) and the scorer
(score287.py):

- the measure: stage 184's agreement a through stage 222's `seed_stability.py` (daf32adad324), unchanged: each code's
  top k principal components (fitted on the training people) as targets, another code's whole code as predictor, K'
  cross-fitted over stage 141's five folds, a = 1 - trace(C_y^-1 C_r) / k, views separately then averaged;
- G both ways on the new people (rule U), with resampled intervals;
- G's directions (rule D): the eigenvectors of the difference of the two "explained" matrices on the training people,
  each scored on the new people;
- the matching of directions across seeds, each direction's part the other code does not predict, and its consensus;
- voxel-wise correlation maps and their summaries (peaks, edge share, spread, spatial agreement).

Everything returned is an aggregate over people except the score vectors, which the scorer keeps on the cluster.
"""

import numpy as np
import seed_stability as S

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
K, K_WIDE = 20, 64
N_MAP, N_MATCH = 3, 5
BOOT, BOOT_SEED = 1000, 287
M_FLOOR, THETA_FLOOR = 0.03, 0.05
MAIN = "kernel"
SEP = 4  # voxels between two listed peaks (8 mm at 2 mm)
N_PEAKS = 10
EDGE = 2.0  # voxels: the mask's edge shell
# the bank's grid (adni_bank.py: the 1 mm MNI grid 181 x 217 x 181 at origin (-90, -126, -72), 2^3 block means after
# trimming each axis to a multiple of 2, then the centre 96^3 box)
GRID_1MM, ORIGIN_MM, BLOCK, RES = (181, 217, 181), (-90.0, -126.0, -72.0), 2, 96


# --- the measure ---------------------------------------------------------------------------------------------------


def targets(codes, train, k):
    """label -> (views, n, k): each code's top k principal components (seed_stability.reduce, fitted on train)."""
    return {lab: S.reduce(c, train, k) for lab, c in codes.items()}


def cross_fits(predictors, plan, tgts, folds, readouts=S.READOUTS, log=None):
    """plan: predictor label -> the target labels it predicts. Returns (ys, preds): ys[t][v] the target as scored
    (stitched, standardized on each fold's fitting rows; the same for every predictor), preds[(p, t)][v][readout]."""
    ys, preds = {}, {}
    for p, ts in plan.items():
        for v in range(len(VIEWS)):
            out = S.cross_fit(predictors[p][v], [tgts[t][v] for t in ts], folds, readouts)
            for t, (y, pr) in zip(ts, out):
                if t in ys and v in ys[t]:
                    assert np.allclose(ys[t][v], y), (p, t, v)
                ys.setdefault(t, {})[v] = y
                preds.setdefault((p, t), {})[v] = pr
        if log:
            log(f"predictor {p}: {len(ts)} targets")
    return ys, preds


def pair_a(ys, preds, rows, k, readout=MAIN):
    """(p, t) -> [a per view] on these rows, over the first k columns."""
    out = {}
    for (p, t), pv in preds.items():
        out[(p, t)] = [S.scores(ys[t][v][rows, :k], pv[v][readout][rows, :k])["a"] for v in range(len(VIEWS))]
    return out


def view_mean(a):
    return {key: float(np.mean(v)) for key, v in a.items()}


def g_point(a_mean, arm, other):
    """G for targets in `arm`: the median a over own-arm pairs minus the median over pairs from `other`."""
    own = [x for (p, t), x in a_mean.items() if t in arm and p in arm and p != t]
    cross = [x for (p, t), x in a_mean.items() if t in arm and p in other]
    return float(np.median(own) - np.median(cross)), len(own), len(cross)


def g_boot(ys, preds, new, counts, arm, other, k, readout=MAIN):
    """G on resamples of the new people (counts: (B, n_new) multiplicities), per resample."""
    own, cross = [], []
    for (p, t), pv in preds.items():
        if t not in arm or not (p in arm or p in other) or p == t:
            continue
        b = np.mean([S.boot_a(ys[t][v][new, :k], pv[v][readout][new, :k], counts) for v in range(len(VIEWS))], 0)
        (own if p in arm else cross).append(b)
    return np.median(np.stack(own), 0) - np.median(np.stack(cross), 0)


def g_summary(point, boots):
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"G": float(point), "lo": float(lo), "hi": float(hi)}


# --- rule U and rule D ---------------------------------------------------------------------------------------------


def rule_u(g, lo, hi, m):
    if g >= m and lo > 0:
        return "holds"
    if abs(g) < m:
        return "no difference"
    if g <= -m and hi < 0:
        return "other predicts better"
    return "unresolved"


def margin(null_g):
    return float(max(M_FLOOR, np.percentile(np.abs(null_g), 95)))


def theta_of(null_max):
    return float(max(THETA_FLOOR, np.percentile(null_max, 95)))


def count(gk, theta):
    return int((np.asarray(gk) >= theta).sum())


def n_of(case_counts):
    return float(np.median(case_counts))


# --- G's directions ------------------------------------------------------------------------------------------------


def explained(y_fit, p_fit, whiten):
    r = y_fit - p_fit
    e = np.eye(y_fit.shape[1]) - whiten @ (r.T @ r / len(y_fit)) @ whiten
    return (e + e.T) / 2


def directions(y, preds_own, preds_other, train, new):
    """One target code and view. y: (n, k) the target as scored; preds_*: (n, k) predictions from the target's other
    seeds and from the other code's seeds. On the training rows: D = mean E(own) - mean E(other), E = I - W C_r W
    (stage 184's explained matrix, W = C_y^-1/2); its eigenvectors, largest first. Each direction's scores, and on the
    new rows its R2 from each prediction (R2_rep: own, R2_other: the other code), G_k = mean R2_rep - mean R2_other."""
    yt = y[train]
    mu = yt.mean(0)
    c = yt - mu
    w = S.inverse_root(c.T @ c / len(yt))
    d = np.mean([explained(yt, p[train], w) for p in preds_own], 0) - np.mean(
        [explained(yt, p[train], w) for p in preds_other], 0)
    lam, vec = np.linalg.eigh((d + d.T) / 2)
    order = np.argsort(lam)[::-1]
    lam, vec = lam[order], vec[:, order]
    coef = w @ vec  # unit-space coefficients: scores = (y - mu) @ coef, unit variance on the training rows
    scores = (y - mu) @ coef

    def r2(p):
        q = (p - mu) @ coef
        sn, qn = scores[new], q[new]
        return 1 - ((sn - qn) ** 2).sum(0) / ((sn - sn.mean(0)) ** 2).sum(0)

    def predicted(p):
        return (p - mu) @ coef

    r2_rep = np.mean([r2(p) for p in preds_own], 0)
    r2_other = np.mean([r2(p) for p in preds_other], 0)
    other_pred = np.mean([predicted(p) for p in preds_other], 0)
    return {"eig": lam, "coef": coef, "mu": mu, "scores": scores, "part": scores - other_pred, "G": r2_rep - r2_other,
            "r2_rep": r2_rep, "r2_other": r2_other, "trace_G": float(np.trace(d) / len(d))}


def direction_r2(case, p, new):
    """Each direction's R2 on the new rows from another predictor's predictions of the target (n, k)."""
    q = (p - case["mu"]) @ case["coef"]
    sn, qn = case["scores"][new], q[new]
    return 1 - ((sn - qn) ** 2).sum(0) / ((sn - sn.mean(0)) ** 2).sum(0)


def all_directions(ys, preds, arms, train, new, k, readout=MAIN):
    """(arm, target label, view) -> directions(...) for every code, seed and view; the other code is the other arm."""
    out = {}
    names = list(arms)
    for arm in names:
        other = [a for a in names if a != arm][0]
        for t in arms[arm]:
            for v in range(len(VIEWS)):
                own = [preds[(p, t)][v][readout][:, :k] for p in arms[arm] if p != t]
                oth = [preds[(p, t)][v][readout][:, :k] for p in arms[other]]
                out[(arm, t, v)] = directions(ys[t][v][:, :k], own, oth, train, new)
    return out


# --- matching across seeds, parts, consensus -----------------------------------------------------------------------


def corr_matrix(a, b):
    a = (a - a.mean(0)) / (a.std(0) + 1e-12)
    b = (b - b.mean(0)) / (b.std(0) + 1e-12)
    return a.T @ b / len(a)


def match(ref, cand, rows):
    """Hungarian match of ref's columns to cand's by |r| on rows: (cand index per ref column, sign, |r|)."""
    from scipy.optimize import linear_sum_assignment

    r = corr_matrix(ref[rows], cand[rows])
    i, j = linear_sum_assignment(-np.abs(r))
    order = np.argsort(i)
    i, j = i[order], j[order]
    return j, np.sign(r[i, j]), np.abs(r[i, j])


def zscore(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-12)


def consensus(cases, arm, labels, v, new, n_map=N_MAP, n_match=N_MATCH, key="part"):
    """The first label's top n_map directions, each other label's top n_match matched to them (on the new rows, by the
    whole scores), signs aligned. Returns the consensus of `key` (n, n_map: the mean of the standardized, sign-aligned
    matched columns), the consensus of the whole scores, per-label matches and |r|, and each seed's aligned columns."""
    ref = cases[(arm, labels[0], v)]
    whole = [zscore(ref["scores"][:, :n_map])]
    part = [zscore(ref[key][:, :n_map])]
    matches = {labels[0]: {"index": list(range(n_map)), "sign": [1.0] * n_map, "r": [1.0] * n_map}}
    for lab in labels[1:]:
        c = cases[(arm, lab, v)]
        j, sg, ar = match(ref["scores"][:, :n_map], c["scores"][:, :n_match], new)
        whole.append(zscore(c["scores"][:, j]) * sg)
        part.append(zscore(c[key][:, j]) * sg)
        matches[lab] = {"index": [int(x) for x in j], "sign": [float(x) for x in sg], "r": [float(x) for x in ar]}
    return {"part": np.mean(part, 0), "whole": np.mean(whole, 0), "matches": matches, "seed_parts": part,
            "seed_whole": whole}


def pc1_consensus(tgts, labels, v, new):
    """R_stop's first principal component, seed consensus: each seed's PC1 sign-aligned to the first seed's."""
    ref = tgts[labels[0]][v][:, 0]
    cols = [zscore(ref)]
    for lab in labels[1:]:
        x = tgts[lab][v][:, 0]
        r = np.corrcoef(ref[new], x[new])[0, 1]
        cols.append(zscore(x) * np.sign(r))
    return np.mean(cols, 0)


def canonical(a, b):
    """Canonical correlations between the columns of a and b (centred)."""
    qa, _ = np.linalg.qr(a - a.mean(0))
    qb, _ = np.linalg.qr(b - b.mean(0))
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


def ridge_r2(x, y, folds, rows_eval):
    """Cross-fitted ridge (RidgeCV over seed_stability's grid; x centred, not scaled, so a column constant on the
    fitting rows predicts nothing) of each column of y from x, R2 on rows_eval. Rows of x and y are the people with x;
    folds index those rows."""
    from sklearn.linear_model import RidgeCV

    pred = np.zeros_like(y, dtype=np.float64)
    n = len(x)
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        m = RidgeCV(alphas=S.RIDGE_ALPHAS, alpha_per_target=True, fit_intercept=True).fit(x[fit], y[fit])
        pred[held] = np.asarray(m.predict(x[held])).reshape(len(held), -1)
    ye, pe = y[rows_eval], pred[rows_eval]
    return 1 - ((ye - pe) ** 2).sum(0) / ((ye - ye.mean(0)) ** 2).sum(0)


def sub_folds(folds, rows):
    """stage 141's folds restricted to `rows` (indices into rows)."""
    at = {r: i for i, r in enumerate(rows.tolist())}
    return [np.array([at[r] for r in f.tolist() if r in at], dtype=int) for f in folds]


# --- voxel maps ----------------------------------------------------------------------------------------------------


class MapAccumulator:
    """Running sums for the voxel-wise Pearson r of each score column with each voxel, over the rows added."""

    def __init__(self, voxels, columns):
        self.n = 0
        self.sx = np.zeros(voxels)
        self.sxx = np.zeros(voxels)
        self.su = np.zeros(columns)
        self.suu = np.zeros(columns)
        self.sxu = np.zeros((voxels, columns))

    def add(self, x, u):
        x = np.asarray(x, dtype=np.float64)
        u = np.asarray(u, dtype=np.float64)
        self.n += len(x)
        self.sx += x.sum(0)
        self.sxx += (x**2).sum(0)
        self.su += u.sum(0)
        self.suu += (u**2).sum(0)
        self.sxu += x.T @ u

    def r(self):
        n = self.n
        cov = self.sxu - np.outer(self.sx, self.su) / n
        vx = np.maximum(self.sxx - self.sx**2 / n, 1e-12)
        vu = np.maximum(self.suu - self.su**2 / n, 1e-12)
        return (cov / np.sqrt(np.outer(vx, vu))).T  # (columns, voxels)

    def mean(self):
        return self.sx / self.n


def to_volume(values, mask):
    out = np.zeros(mask.shape, dtype=np.float32)
    out[mask] = values
    return out


def bank_to_mni(ijk):
    """A bank voxel's centre in MNI mm (adni_bank: trim to a multiple of 2, 2^3 blocks, centre 96^3 box)."""
    out = []
    for i, n, o in zip(ijk, GRID_1MM, ORIGIN_MM):
        blocks = n // BLOCK
        shift = (RES - blocks) // 2 if blocks < RES else -((blocks - RES) // 2)  # bank index = block index + shift
        trim = (n % BLOCK) // 2
        b = i - shift
        out.append(o + trim + BLOCK * b + (BLOCK - 1) / 2)
    return tuple(float(x) for x in out)


def peaks(vol, mask, n=N_PEAKS, sep=SEP):
    """The n largest |r| voxels at least sep voxels apart: [(ijk, mni, r)]."""
    a = np.where(mask, np.abs(vol), 0.0)
    out = []
    grid = np.indices(vol.shape)
    for _ in range(n):
        idx = np.unravel_index(int(np.argmax(a)), vol.shape)
        if a[idx] <= 0:
            break
        out.append(([int(x) for x in idx], bank_to_mni(idx), float(vol[idx])))
        d2 = sum((g - i) ** 2 for g, i in zip(grid, idx))
        a[d2 <= sep**2] = 0.0
    return out


def edge_share(vol, mask, edge=EDGE):
    """The share of the map's r2 within `edge` voxels of the mask's edge, and that shell's share of the mask."""
    from scipy.ndimage import distance_transform_edt

    shell = mask & (distance_transform_edt(mask) <= edge)
    r2 = vol[mask] ** 2
    return float((vol[shell] ** 2).sum() / max(r2.sum(), 1e-12)), float(shell.sum() / mask.sum())


def spread(vol, mask):
    """The share of the mask's voxels at or above half the map's peak |r|."""
    a = np.abs(vol[mask])
    return float((a >= 0.5 * a.max()).mean()) if a.max() > 0 else 0.0


def spatial_r(a, b, mask):
    return float(np.corrcoef(a[mask], b[mask])[0, 1])
