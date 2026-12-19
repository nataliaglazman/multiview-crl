"""Stage 271's shared code (rules: causal/stage271/NOTES.md). Labels only score.

- ``kernel_r2_multi``: stage 145's C1 readout (``crop_gate.kernel_r2``: standardized features, standardized target,
  5-fold cross-fitted kernel ridge, GridSearchCV over crop_gate.GRID with cv=3 inside each fold) for many targets at
  once. Same folds, same grid order, same solver call as scikit-learn (``scipy.linalg.solve(..., assume_a="pos")``);
  only the loop over targets is shared. ``test_core271`` checks it against crop_gate.kernel_r2.
- ``Residualizer``: a factor minus its kernel-ridge prediction from other factors, fitted on the 2,000 training
  subjects' true factors (same grid, cv=3) and applied to the test subjects.
- truth sets, pairs and the pair targets: w_k = z_k - E[z_k | z_{S-k}] for a shared factor k (the oracle intersection
  z_S reads it fully, a code without k reads nothing) and r_k = z_k - E[z_k | z_S] for a factor only one parcel holds
  (any function of z_S reads it at zero in the population).
- ``make_flow``: stage 249's invertible coupling flow (``noise249.make_flow``), copied unchanged.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import linalg

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "stage137"))
import crop_gate as G  # noqa: E402

NAMES = list(G.NAMES)  # brain, ventricle, burden, thickness, temporal, lr, sulcal
COLUMNS = list(G.COLUMNS)
ALPHAS = list(G.GRID["alpha"])
GAMMAS = list(G.GRID["gamma"])
BANK = G.BANK
STAGE151 = HERE.parent / "stage151"
STEP_A = STAGE151 / "geometric" / "step_a.json"
TARGETS151 = STAGE151 / "geometric" / "targets.npz"
PARCELS = [f"g{i:02d}" for i in range(16)]
VIEWS = ("T1", "FLAIR")
LINE = 0.10  # stage 151's line: a factor shows when its unique part reads at least this
BAND = 0.03  # within this of the line a code's entry is borderline (neither required nor forbidden)


# --- the reader --------------------------------------------------------------------------------------------------


def standardized(x):
    return G.standardized(x)


def _kfold(n, k, shuffle=False, seed=None):
    from sklearn.model_selection import KFold

    return list(KFold(k, shuffle=shuffle, random_state=seed if shuffle else None).split(np.zeros((n, 1))))


def _sqdist(a, b, same=False):
    """scikit-learn's squared euclidean_distances: -2 a.b, + |a|^2, + |b|^2, clipped at 0, diagonal 0 when same."""
    d = -2.0 * (a @ b.T)
    d += (a * a).sum(1)[:, None]
    d += (b * b).sum(1)[None, :]
    np.maximum(d, 0, out=d)
    if same:
        np.fill_diagonal(d, 0.0)
    return d


def _solve(K, y, alpha):
    """scikit-learn's _solve_cholesky_kernel with one alpha (many targets solved together, as it does)."""
    A = K.copy()
    A.flat[:: len(A) + 1] += alpha
    try:
        return linalg.solve(A, y, assume_a="pos", overwrite_a=False)
    except np.linalg.LinAlgError:
        return linalg.lstsq(A, y)[0]


def _r2_cols(y, p):
    """r2_score per target column; p may carry leading axes (settings)."""
    num = ((y - p) ** 2).sum(-2)
    den = ((y - y.mean(0)) ** 2).sum(0)
    return 1.0 - num / den


def grid_fit_predict(xtr, ytr, xte):
    """GridSearchCV(KernelRidge("rbf"), GRID, cv=3) for each target column, refit on all of xtr, predict xte.
    Settings in ParameterGrid's order (alpha outer, gamma inner); the first best mean score wins, as rank 'min' then
    argmin does. Returns (predictions (n_te, T), chosen setting index per target)."""
    t = ytr.shape[1]
    d_tr, d_te = _sqdist(xtr, xtr, same=True), _sqdist(xte, xtr)
    inner = _kfold(len(xtr), 3)
    scores = np.zeros((len(ALPHAS), len(GAMMAS), t))
    for gi, g in enumerate(GAMMAS):
        k = np.exp(-g * d_tr)
        for itr, ite in inner:
            k_in, k_out = k[np.ix_(itr, itr)], k[np.ix_(ite, itr)]
            for ai, a in enumerate(ALPHAS):
                scores[ai, gi] += _r2_cols(ytr[ite], k_out @ _solve(k_in, ytr[itr], a))
    scores /= len(inner)
    best = scores.reshape(len(ALPHAS) * len(GAMMAS), t).argmax(0)
    pred = np.empty((len(xte), t))
    for gi, g in enumerate(GAMMAS):
        sel = np.flatnonzero(best % len(GAMMAS) == gi)
        if not len(sel):
            continue
        k, k_te = np.exp(-g * d_tr), np.exp(-g * d_te)
        for ai, a in enumerate(ALPHAS):
            cols = sel[best[sel] // len(GAMMAS) == ai]
            if len(cols):
                pred[:, cols] = k_te @ _solve(k, ytr[:, cols], a)
    return pred, best


def kernel_r2_multi(features, targets, seed=0, settings=False):
    """crop_gate.kernel_r2 for every column of ``targets`` (n, T): held-out R2 per target (T,)."""
    x = standardized(features)
    targets = np.asarray(targets, np.float64)
    if targets.ndim == 1:
        targets = targets[:, None]
    y = np.column_stack([standardized(targets[:, j].reshape(-1, 1))[:, 0] for j in range(targets.shape[1])])
    pred = np.empty_like(y)
    chosen = []
    for tr, te in _kfold(len(x), 5, True, seed):
        pred[te], best = grid_fit_predict(x[tr], y[tr], x[te])
        chosen.append(best)
    r2 = 1.0 - np.mean((y - pred) ** 2, 0) / y.var(0)
    return (r2, np.array(chosen)) if settings else r2


# --- factors and residual targets ----------------------------------------------------------------------------------


def factors(split):
    """The bank's true factors (n, 7) in NAMES order."""
    return np.load(BANK / f"{split}_zc.npy")[:, COLUMNS].astype(np.float64)


class Residualizer:
    """z_k minus its kernel-ridge prediction from z_given, fitted on the training subjects (each factor and the given
    set standardized by training statistics; GRID, cv=3) and applied to the test subjects. Cached per given set."""

    def __init__(self, z_train, z_test):
        self.z_train, self.z_test = np.asarray(z_train, np.float64), np.asarray(z_test, np.float64)
        mu, sd = self.z_train.mean(0), self.z_train.std(0)
        self.s_train, self.s_test = (self.z_train - mu) / sd, (self.z_test - mu) / sd
        self.cache = {}

    def given(self, given):
        """(7, n_test) residuals of every factor on the set ``given`` (a tuple of factor indices; empty = itself)."""
        given = tuple(sorted(given))
        if given not in self.cache:
            if not given:
                self.cache[given] = self.s_test.T.copy()
            else:
                pred, _ = grid_fit_predict(self.s_train[:, given], self.s_train, self.s_test[:, given])
                self.cache[given] = (self.s_test - pred).T
        return self.cache[given]

    def fill(self, given_sets, jobs=1):
        """Compute the residuals for many given sets in parallel (joblib), then cache them."""
        from joblib import Parallel, delayed

        todo = sorted({tuple(sorted(g)) for g in given_sets} - set(self.cache) - {()})
        fits = Parallel(n_jobs=jobs)(delayed(grid_fit_predict)(self.s_train[:, g], self.s_train, self.s_test[:, g])
                                     for g in todo)
        for g, (pred, _) in zip(todo, fits):
            self.cache[g] = (self.s_test - pred).T
        return self

    def needed(self, shared, unique):
        """The given sets a pair's targets use."""
        return [tuple(j for j in shared if j != k) for k in shared] + ([tuple(shared)] if unique else [])

    def w(self, k, shared):
        """A shared factor's part the other shared factors do not explain."""
        return self.given(tuple(j for j in shared if j != k))[k]

    def r(self, k, shared):
        """A factor's part the shared factors do not explain."""
        return self.given(tuple(shared))[k]


# --- truth sets and pairs ------------------------------------------------------------------------------------------


def step_a_sets(line=LINE):
    """Stage 151's step A on the 16 geometric parcels: per parcel the factor indices whose unique part reads at least
    ``line`` in both views (Codex's 120-pair table)."""
    a = json.loads(STEP_A.read_text())
    return {c: tuple(j for j, f in enumerate(NAMES) if all(a["regions"][c][v]["unique"][f] >= line for v in VIEWS))
            for c in PARCELS}


def status_from_reads(reads, line=LINE, band=BAND):
    """reads: {view: (7,) R2 of each factor's unique part from the parcel's block}. Per factor 'in' (both views at
    least line + band), 'out' (both below line - band) or 'border'."""
    lo = np.minimum(np.asarray(reads["T1"]), np.asarray(reads["FLAIR"]))
    hi = np.maximum(np.asarray(reads["T1"]), np.asarray(reads["FLAIR"]))
    return ["in" if lo[j] >= line + band else "out" if hi[j] < line - band else "border" for j in range(len(NAMES))]


def status_from_sets(sets, n_factors=len(NAMES)):
    """Exact sets (the oracle): 'in' or 'out', never borderline."""
    return {c: ["in" if j in s else "out" for j in range(n_factors)] for c, s in sets.items()}


def pair_truth(si, sj):
    """S: in both; U: in one and out of the other; the rest (border in either, or out of both) are not read."""
    shared = tuple(j for j in range(len(si)) if si[j] == "in" and sj[j] == "in")
    unique = tuple(j for j in range(len(si)) if {si[j], sj[j]} == {"in", "out"})
    return shared, unique


def pairs():
    return list(itertools.combinations(PARCELS, 2))


def kind_of(shared):
    """Codex's five pair kinds, by the shared factors' names."""
    names = {NAMES[j] for j in shared}
    base = {"brain", "lr"}
    if not base <= names:
        return "other"
    rest = names - base
    return {frozenset(): "global", frozenset({"thickness", "sulcal"}): "global+thickness+sulcal",
            frozenset({"temporal"}): "global+temporal",
            frozenset({"thickness", "sulcal", "temporal"}): "global+thickness+sulcal+temporal",
            frozenset({"burden"}): "global+burden"}.get(frozenset(rest), "other")


# --- pair verdicts -------------------------------------------------------------------------------------------------

COMPLETE_SHARE = 0.70  # a shared factor is kept when every read is at least this share of the inputs' weakest read


def pair_verdict(shared, unique, head_reads, input_reads):
    """head_reads: list of {k: R2} over the pair's four reads (two sides x two views) of the head's code, w targets for
    shared k and r targets for unique k. input_reads: {k: R2} the inputs' weakest read of w_k (two parcels x two views).
    Returns (recovered, missing shared factors, leaking unique factors)."""
    missing = sorted({k for k in shared for h in head_reads if h[k] < COMPLETE_SHARE * input_reads[k]})
    leaking = sorted({k for k in unique for h in head_reads if h[k] >= LINE})
    return (not missing and not leaking), missing, leaking


def majority(flags, need=2):
    return sum(bool(f) for f in flags) >= need


# --- the flow (stage 249's noise249.make_flow, unchanged) ------------------------------------------------------------

LAYERS, HIDDEN = 3, 16


def make_flow(rng, d, gamma, layers=LAYERS, hidden=HIDDEN):
    """A seed's flow on d standardized coordinates: `layers` times rotate (x @ Q), shift the second half by
    gamma * tanh(a W1 + b1) W2 of the first half a, rotate back (x @ Q'). Returns (forward, inverse). The parameters
    are drawn whatever gamma is, so every gamma sees the same flows; at gamma = 0 both return their input unchanged."""
    half = d // 2
    params = []
    for _ in range(layers):
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        w1 = rng.standard_normal((half, hidden)) / np.sqrt(half)
        b1 = rng.standard_normal(hidden) * 0.5
        w2 = rng.standard_normal((hidden, d - half)) / np.sqrt(hidden)
        params.append((q, w1, b1, w2))

    def layer(x, q, w1, b1, w2, sign):
        y = x @ q
        a = y[:, :half]
        return np.hstack([a, y[:, half:] + sign * gamma * np.tanh(a @ w1 + b1) @ w2]) @ q.T

    def forward(x):
        if gamma == 0:
            return x
        for p in params:
            x = layer(x, *p, 1.0)
        return x

    def inverse(x):
        if gamma == 0:
            return x
        for p in reversed(params):
            x = layer(x, *p, -1.0)
        return x

    return forward, inverse


def linear_r2(x, y):
    """Mean in-sample linear R2 of y's columns from x (a curvature description, not a reader)."""
    x1 = np.column_stack([x, np.ones(len(x))])
    coef, *_ = np.linalg.lstsq(x1, y, rcond=None)
    res = y - x1 @ coef
    return float(np.mean(1 - res.var(0) / y.var(0)))


# --- method L: linear CCA ------------------------------------------------------------------------------------------


def cca_embed(tr, te, pair_list, widths, rows=None, ridge=1e-6):
    """Linear CCA per pair at the given width, fitted on the cross-modal fitting rows (parcel i's T1 rows against
    parcel j's FLAIR rows, stacked with i's FLAIR against j's T1); side A's projection applied to parcel i's reading
    inputs in both views, side B's to parcel j's. tr/te: {parcel: (2, n, d)}. Returns [P][side][view] -> (n_te, w)."""
    emb = []
    for p, (i, j) in enumerate(pair_list):
        a_i, a_j = (tr[i], tr[j]) if rows is None else (tr[i][:, rows], tr[j][:, rows])
        xa = np.vstack([a_i[0], a_i[1]])
        xb = np.vstack([a_j[1], a_j[0]])
        ma, mb = xa.mean(0), xb.mean(0)
        xa, xb = xa - ma, xb - mb
        ca, cb, cab = xa.T @ xa / len(xa), xb.T @ xb / len(xb), xa.T @ xb / len(xa)
        wa = np.linalg.inv(np.linalg.cholesky(ca + ridge * np.eye(len(ca)))).T
        wb = np.linalg.inv(np.linalg.cholesky(cb + ridge * np.eye(len(cb)))).T
        u, _, vt = np.linalg.svd(wa.T @ cab @ wb)
        pa, pb = wa @ u[:, : widths[p]], wb @ vt.T[:, : widths[p]]
        emb.append([[(te[i][v] - ma) @ pa for v in range(2)], [(te[j][v] - mb) @ pb for v in range(2)]])
    return emb
