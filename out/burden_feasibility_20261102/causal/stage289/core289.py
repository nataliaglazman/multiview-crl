"""Stage 289 (rules in causal/stage289/NOTES.md, written 21 Dec 2026 before this code or any result): is R_stop's lead
over ae512 (stage 287: G_R +.129) the same content, bent? Shared by the noise check (sim289.py) and the scorer
(score289.py):

- the bent copy: a code's top 20 principal components (standardized per unit and fitted on the training people, each
  divided by its SD there) passed through stage 249's coupling flow at strength gamma, the rest of the code unchanged;
  one to one at every gamma;
- the leads, with both readers, through stage 287's measure (unchanged);
- rule B: gamma*, where the bent copy's curved lead reaches the real one; Delta, its straight lead there minus the real
  straight lead; the margin m_B and the reading.

Everything returned is an aggregate over people, except the codes and bent copies, which stay where they are made.
"""

import numpy as np

import core287 as C
import seed_stability as S

K = 20
GAMMAS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
LAYERS, HIDDEN = 3, 16  # stage 249's flow
STREAM = 289
M_FLOOR = 0.01
THETA = 0.05  # stage 287's theta (its floor bound)
P_PASS, NB_FALSE_MAX = 16, 3  # P: "not a bend" in at least 16 of 20 draws; N_B: at most 3 of 30 false
NOT_BEND, LIKE_BEND, UNRESOLVED = "not a bend of this kind", "like a bend of this kind", "unresolved"


# --- the flow and the bent copy --------------------------------------------------------------------------------------


def make_flow(rng, d, gamma, layers=LAYERS, hidden=HIDDEN):
    """A seed's flow on d standardized coordinates: `layers` times rotate (x @ Q), shift the second half by
    gamma * tanh(a W1 + b1) W2 of the first half a, rotate back (x @ Q'). Returns (forward, inverse). The parameters
    are drawn whatever gamma is, so every gamma sees the same flows; at gamma = 0 both return their input unchanged.
    (Stage 249's noise249.make_flow, copied unchanged; a test checks the two against each other.)"""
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


def flow_rng(*key):
    return np.random.default_rng([STREAM, *key])


def fix_signs(v):
    """Each column's largest entry (by size) made positive, so the bend does not depend on the SVD's sign choice."""
    idx = np.argmax(np.abs(v), axis=0)
    return v * np.sign(v[idx, np.arange(v.shape[1])])


def components(code, train, k=K):
    """One view (n, units): z (standardized per unit on train, as seed_stability.reduce), V (units, k) its top k
    principal components on train (signs fixed), the scores' SD on train, and the top k's share of z's variance on
    train."""
    z_fit, z = S.standardize(code[train], code)
    _, sv, vt = np.linalg.svd(z_fit, full_matrices=False)
    v = fix_signs(vt[:k].T)
    sd = (z[train] @ v).std(0)
    return z, v, sd, float((sv[:k] ** 2).sum() / (sv**2).sum())


def bend(code, train, gamma, key, k=K):
    """The bent copy of one view's code: z with its top k components w (scores / SD) replaced by F_gamma(w), the flow's
    parameters drawn from stream [289, *key]. Returns (B, err, share): err is the largest absolute difference between
    z and B with the flow undone (gate F)."""
    z, v, sd, share = components(code, train, k)
    w = (z @ v) / sd
    fwd, inv = make_flow(flow_rng(*key), k, gamma)
    b = z + ((fwd(w) - w) * sd) @ v.T
    w_bent = (b @ v) / sd
    back = b - ((w_bent - inv(w_bent)) * sd) @ v.T
    return b, float(np.max(np.abs(back - z))), share


def split(code, train, k=K):
    """One view's code outside its top k components (z - s V^T) and its top k alone (s): what can read around a bend."""
    z, v, _, _ = components(code, train, k)
    s = z @ v
    return z - s @ v.T, s


# --- the leads -------------------------------------------------------------------------------------------------------


def bent_label(gamma, lab, draw=0):
    return f"bent{gamma:g}{'' if draw == 0 else f'#{draw}'}|{lab}"


def own_median(means, r_labs):
    return float(np.median([x for (p, t), x in means.items() if p in r_labs and t in r_labs and p != t]))


def g_bent(means, r_labs, gamma, draw=0):
    """The bent copy's lead at gamma: the own median minus the median over bent copy of seed j -> seed i, i != j."""
    cross = [means[(bent_label(gamma, j, draw), i)] for j in r_labs for i in r_labs if i != j]
    return own_median(means, r_labs) - float(np.median(cross))


def bend_cost(means, r_labs, gamma, draw=0):
    """Described: the median a of the bent copy of seed j -> seed j (the bend alone)."""
    return float(np.median([means[(bent_label(gamma, j, draw), j)] for j in r_labs]))


def curves(means, r_labs, gammas=GAMMAS):
    """G_b at every gamma; G_b(0) = 0 by definition (at gamma 0 the bent copy is z, which is the code: gate Z)."""
    return [0.0 if g == 0 else g_bent(means, r_labs, g) for g in gammas]


# --- rule B ----------------------------------------------------------------------------------------------------------


def crossing(gammas, values, target):
    """The smallest gamma at which the curve through (gammas, values), joined linearly, reaches target; None if none."""
    g, v = np.asarray(gammas, float), np.asarray(values, float)
    if v[0] >= target:
        return float(g[0])
    for i in range(1, len(g)):
        if v[i] >= target:
            return float(g[i - 1] + (target - v[i - 1]) / (v[i] - v[i - 1]) * (g[i] - g[i - 1]))
    return None


def at(gammas, values, x):
    return float(np.interp(x, gammas, values))


def neighbours(gammas, gamma_star):
    """The two grid values either side of gamma* (the last two if gamma* is None; never gamma 0, which has no bent
    copy of its own: .5 and 1 if gamma* is at most .5)."""
    g = list(gammas)
    if gamma_star is None:
        return g[-2], g[-1]
    hi = next((x for x in g if x >= gamma_star), g[-1])
    i = max(g.index(hi), 2)
    return g[i - 1], g[i]


def delta(gammas, g_k, g_l, real_k, real_l):
    """(gamma*, Delta): Delta = the straight lead at gamma* minus the real straight lead; both None if no gamma*."""
    gs = crossing(gammas, g_k, real_k)
    if gs is None:
        return None, None
    return gs, at(gammas, g_l, gs) - real_l


def reading(gamma_star, d, m_b):
    if gamma_star is None or d >= m_b:
        return NOT_BEND
    if abs(d) < m_b:
        return LIKE_BEND
    return UNRESOLVED


def margin_b(deltas):
    """m_B: the larger of .01 and the 95th percentile of |Delta| over the bend worlds' draws that have a gamma*."""
    vals = [abs(x) for x in deltas if x is not None]
    return float(max(M_FLOOR, np.percentile(vals, 95))) if vals else float("inf")


# --- the bend's directions (described) -------------------------------------------------------------------------------


def bend_spectrum(ys, preds, r_labs, gamma, train, new, k=K, draw=0, readout=C.MAIN):
    """Stage 287's rule D with the bent copies in ae512's place: for each seed i and view, the directions of D = mean
    E(other R_stop seeds -> i) - mean E(bent copies of the other seeds -> i). Per case the count over THETA and the
    leads of directions 1 and 10; their medians over the six cases."""
    per = []
    for i in r_labs:
        for v in range(len(C.VIEWS)):
            own = [preds[(j, i)][v][readout][:, :k] for j in r_labs if j != i]
            oth = [preds[(bent_label(gamma, j, draw), i)][v][readout][:, :k] for j in r_labs if j != i]
            d = C.directions(ys[i][v][:, :k], own, oth, train, new)
            per.append({"count": C.count(d["G"], THETA), "lead1": float(d["G"][0]), "lead10": float(d["G"][9]),
                        "G": [float(x) for x in d["G"]]})
    return {"cases": per, "n": float(np.median([c["count"] for c in per])),
            "lead1": float(np.median([c["lead1"] for c in per])), "lead10": float(np.median([c["lead10"] for c in per]))}
