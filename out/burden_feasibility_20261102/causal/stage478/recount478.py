"""Stage 478, the main numbers counted again (RULES.md, check 3). Written before any number of the stage was opened, without agree478.py's code or
that of the programs it calls (align474, read420, read384, score260, styleout418): the projection is solved as one symmetric-definite eigenproblem on the raw codes, a trip is the
product of the two lines, the paper's reader is written out again on the codes themselves, and the words are written again from the rules.
Shared: who the people are, their measures and folds, the made-up changes, the weights of the 253 measures, and the seeds of the draws.
  python recount478.py count [jobs] | compare"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve, svd
from scipy.spatial.distance import cdist

HERE, O = Path(__file__).resolve().parent, Path("/data/natalia/stage478")
SEEDS, KINDS, STEPS = (42, 1, 2), ("one", "detail", "cross", "big", "plain", "autodetail", "untrained"), ("as", "x", "xt", "t")


def shared():
    """People, measures (scaled), folds, weights of the measures, draws of people."""
    sys.path.insert(0, str(HERE.parent / "stage471"))
    import look471 as L
    import read420 as A

    import adni_anchors

    p = L.people()
    groups, gw = A.P.groups_of()
    n = int(p.held.sum())
    draws = np.vstack([np.arange(n), adni_anchors.boot_indices(n, seed=p.seed)])
    return p.held, p.y, p.folds, gw[:253, groups.index(A.MAIN)], draws


# ---- the codes
def project(base, copies, wanted):
    """The repair's second step, learned on the training people's codes and their changed copies: W v = l B v, directions with l above 1 out."""
    mean, sd = base.mean(0), base.std(0)
    b, c = (base - mean) / sd, (copies - mean) / sd
    within = sum((c[:, i] - c.mean(1)).T @ (c[:, i] - c.mean(1)) for i in range(c.shape[1])) / (len(c) * (c.shape[1] - 1))
    between = np.cov(b.T)
    between += .001 * np.trace(between) / len(between) * np.eye(len(between))
    l, v = eigh(within, between)
    v = v[:, l > 1]
    keep = np.eye(len(between)) - v @ v.T @ between
    return [((x - mean) / sd) @ keep for x in wanted], v.shape[1]


def codes(kind, seed, step):
    """{condition: [T1, FLAIR]}, numbers with mean 0 and spread 1 over nobody in particular."""
    with np.load(O / f"local/{kind}_{seed}.npz") as d:
        got = {c: d[c].astype(np.float64) for c in ("clean", "moved", "curve")}
    if "x" not in step:
        return {c: list(x) for c, x in got.items()}, None
    out, taken = {c: [] for c in got}, []
    for v, view in enumerate(("t1", "flair")):
        with np.load(O / f"local/raw_{kind}_{seed}_{view}.npz") as d:
            made, k = project(d["base"].astype(np.float64), d["copies"].astype(np.float64), [got[c][v] for c in got])
        taken.append(k)
        for c, x in zip(got, made):
            out[c].append(x)
    return out, taken


def line(a, b, train, ask):
    """W: b about a W, fitted on train, its penalty the one that guesses the people in ask best (each group around its own mean)."""
    x, y = a[train] - a[train].mean(0), b[train] - b[train].mean(0)
    s, c, xa, ya = x.T @ x / len(x), x.T @ y / len(x), a[ask] - a[ask].mean(0), b[ask] - b[ask].mean(0)
    tried = [solve(s + q * np.eye(len(s)), c, assume_a="pos") for q in 10.0 ** np.linspace(-4, 2, 25)]
    return min(tried, key=lambda w: ((ya - xa @ w) ** 2).sum())


# ---- straight lines and the paper's reader
def alike(x, rows):
    return (x - x[rows].mean(0)) / x[rows].std(0)


def leave_out(u, s, t, q, mean=True):
    """What each left-out person of the fit would be missed by, for a ridge with penalty q on the singular values s; mean: the average is fitted too."""
    h = s**2 / (s**2 + q)
    return (t - u @ (h[:, None] * (u.T @ t))) / (1 - (1 / len(t) if mean else 0) - u**2 @ h)[:, None]


def straight(x, y, fit, out, penalties):
    """Each column of y with its own penalty. Returns the guesses for out, and what is left in fit."""
    m, t = y[fit].mean(0), y[fit] - y[fit].mean(0)
    c = x[fit].mean(0)
    try:
        u, s, vt = svd(x[fit] - c, full_matrices=False)
    except np.linalg.LinAlgError:   # the quick routine gives up on some codes whose sizes fall steeply; the slow one does not
        u, s, vt = svd(x[fit] - c, full_matrices=False, lapack_driver="gesvd")
    on = s > s[0] * 1e-5
    u, s, vt = u[:, on], s[on], vt[on]
    qs = penalties(s)
    miss = np.array([(leave_out(u, s, t, q) ** 2).sum(0) for q in qs])
    q = np.asarray(qs)[miss.argmin(0)]
    k = u.T @ t / (s[:, None] ** 2 + q)
    return m + (x[out] - c) @ vt.T @ (s[:, None] * k), t - u @ (s[:, None] ** 2 * k)


def reader(x, ask, y, fit):
    """The paper's: a straight line, then a Gaussian kernel on what it leaves. x: everybody's code (blocks side by side), scaled over fit; ask: the codes to read, one row a person."""
    n = len(fit)
    both = np.vstack([x[fit], ask])
    line_, left = straight(both, np.vstack([y[fit], np.zeros((len(ask), y.shape[1]))]), np.arange(n), np.arange(n, len(both)), lambda s: 10.0 ** np.linspace(-3, 5, 17))
    near, far, best, found = cdist(x[fit], x[fit], "sqeuclidean"), cdist(ask, x[fit], "sqeuclidean"), np.full(y.shape[1], np.inf), np.zeros((len(ask), y.shape[1]))
    for wide in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        e, v = np.linalg.eigh(np.exp(-wide / x.shape[1] * near))
        k, vl = np.exp(-wide / x.shape[1] * far), v.T @ left
        for q in (1e-3, 1e-2, .1, 1, 10, 100):
            weights = v @ (vl / (np.maximum(e, 0) + q)[:, None])
            miss = ((weights / (v**2 @ (1 / (np.maximum(e, 0) + q)))[:, None]) ** 2).sum(0)   # the inverse's own way to leave one out
            on = miss < best
            best[on] = miss[on]
            found[:, on] = k @ weights[:, on]
    return line_ + found


def explained(y, guess, draws):
    """R2 for the people as they are and for each draw: (draws, columns)."""
    out = np.empty((len(draws), y.shape[1]))
    for i, d in enumerate(draws):
        out[i] = 1 - ((y[d] - guess[d]) ** 2).sum(0) / ((y[d] - y[d].mean(0)) ** 2).sum(0)
    return out


def one(kind, seed, step, held, y, folds, gw, draws):
    path = O / f"recount/{kind}_{seed}_{step}.npz"
    if path.exists():
        return
    x, taken = codes(kind, seed, step)
    train, new, n = np.flatnonzero(~held), np.flatnonzero(held), len(held)
    y = (y - y.mean(0)) / y.std(0)
    with np.load(O / "local/truth.npz") as d:
        change = {"brightness": ("curve", d["curve"].astype(np.float64)[..., None]), "position": ("moved", d["moved"].astype(np.float64))}
    guess = {k: np.zeros(y.shape) for k in ("both", "T1", "FLAIR", "moved scans")} | {k: np.zeros(t.shape) for k, (_, t) in change.items()}
    goal = {k: (t - t.mean(1, keepdims=True)) / t.std(1, keepdims=True) for k, (_, t) in change.items()}
    miss = np.zeros((2, 2, n))
    for fit, out in folds:
        a, b = np.intersect1d(new, fit), np.intersect1d(new, out)
        z = x
        if "t" in step:
            c = {k: [alike_to(w[v], x["clean"][v][train]) for v in range(2)] for k, w in x.items()}
            go, back = line(c["clean"][0], c["clean"][1], train, a), line(c["clean"][1], c["clean"][0], train, a)
            z = {k: [w[0] @ go @ back, w[1] @ back @ go] for k, w in c.items()}
        q = [alike(w, a) for w in z["clean"]]
        for v in range(2):
            g, _ = straight(q[1 - v], q[v], a, b, lambda s: s[0] ** 2 * 10.0 ** np.linspace(-7, 1, 25))
            miss[0, v, b], miss[1, v, b] = ((q[v][b] - g) ** 2).sum(1), (q[v][b] ** 2).sum(1)
        s = {k: [alike_to(w[v], z["clean"][v][fit]) for v in range(2)] for k, w in z.items()}
        w = np.hstack(s["clean"])
        guess["both"][out], guess["moved scans"][out] = np.split(reader(w, np.vstack([w[out], np.hstack(s["moved"])[out]]), y, fit), 2)   # learned on the scans as they are, used on both
        for v, name in enumerate(("T1", "FLAIR")):
            guess[name][out] = reader(s["clean"][v], s["clean"][v][out], y, fit)
            for k, (c, _) in change.items():
                w = alike(z[c][v], fit)
                guess[k][v][out] = reader(w, w[out], goal[k][v], fit)
    got = {k: explained(y[new], guess[k][new], draws) @ gw for k in ("both", "T1", "FLAIR", "moved scans")}
    got |= {k: np.mean([explained(goal[k][v][new], guess[k][v][new], draws).mean(1) for v in range(2)], 0) for k in change}
    at = miss[:, :, new]
    got["agreement"] = np.array([np.mean([1 - at[0, v, d].sum() / at[1, v, d].sum() for v in range(2)]) for d in draws])
    assert all(np.isfinite(v).all() and len(v) == len(draws) for v in got.values())
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **got, taken=np.array(taken if taken else [0, 0]))
    print("COUNTED", kind, seed, step, flush=True)


def alike_to(x, rows):
    return (x - rows.mean(0)) / rows.std(0)


def count(jobs):
    from joblib import Parallel, delayed

    import recount478 as me

    s = shared()
    Parallel(n_jobs=jobs)(delayed(me.one)(k, seed, step, *s) for step in STEPS for k in KINDS for seed in SEEDS)
    print("COUNT DONE", flush=True)


# ---- intervals and words, from RULES.md
def interval(x):
    """x (3 copies, 1 + draws): copies drawn again beside the people; the seed of the draws of copies is the study's."""
    pick = np.random.default_rng([406, len(x)]).integers(0, len(x), (x.shape[1] - 1, len(x)))
    again = [np.mean([x[c, i + 1] for c in row]) for i, row in enumerate(pick)]
    return float(x[:, 0].mean()), float(np.percentile(again, 2.5)), float(np.percentile(again, 97.5)), x[:, 0].tolist()


def first(d):
    if d[1] > -.03:
        return "KEPT"
    return "LOWER" if d[0] <= -.03 and d[2] < 0 and all(c < 0 for c in d[3]) else "CAN'T TELL"


def second(d):
    for sign, word in ((1, "RAISES IT"), (-1, "LOWERS IT")):
        if sign * d[0] >= .03 and min(sign * d[1], sign * d[2]) > 0 and all(sign * c > 0 for c in d[3]):
            return word
    return "ABOUT THE SAME" if d[1] > -.03 and d[2] < .03 else "CAN'T TELL"


def third(agree, read, bright, place):
    good = [first(agree) == "KEPT", read[0] >= .015 and read[1] > 0 and all(c > 0 for c in read[3]), bright[0] <= -.05 and bright[2] < 0 and all(c < 0 for c in bright[3]) and place[0] <= place[1]]
    bad = [first(agree) == "LOWER", read[0] < .015 and read[2] < .03, bright[0] > -.05 and bright[1] > -.05]
    return "NO" if any(bad) else "YES" if all(good) else "CAN'T TELL"


def compare():
    z = {(k, s, t): dict(np.load(O / f"recount/{k}_{s}_{t}.npz")) for k in KINDS for s in SEEDS for t in STEPS}
    said, taken = json.loads((HERE / "results/answer.json").read_text()), json.loads((HERE / "results/taken_out.json").read_text())
    get = lambda what, k, t: np.stack([z[k, s, t][what] for s in SEEDS])
    names = {"agreement": "agreement", "both": "side", "T1": "T1", "FLAIR": "FLAIR", "brightness": "brightness", "position": "position", "moved scans": "moved scans"}
    far, worst, out, words = {}, 0.0, {}, []
    for k in KINDS:
        for t in STEPS:
            for mine, theirs in names.items():
                d, e = interval(get(mine, k, t)), said[f"{k}|{'' if t == 'as' else t}"][theirs]
                out[f"{k}|{t}|{mine}"] = d
                far[mine] = max(far.get(mine, 0), *np.abs(np.array(d[3]) - e[3]))
                worst = max(worst, *np.abs(np.array(d[:3]) - e[:3]))
    for k in ("detail", "cross", "big", "autodetail"):
        d1, d2 = interval(get("agreement", k, "x") - get("agreement", "one", "as")), interval(get("agreement", k, "x") - get("agreement", k, "as"))
        d3 = [interval(get(w, k, "xt") - get(w, "one", "as")) for w in ("agreement", "both", "brightness")]
        mine = [first(d1), second(d2), third(*d3, (get("position", k, "xt")[:, 0].mean(), get("position", "one", "as")[:, 0].mean()))]
        theirs = [said[f"questions {k}"][q][0] for q in "123"]
        words.append(mine == theirs)
        out[f"words {k}"] = mine
        print(f"{k}: {mine}" + ("" if mine == theirs else f" BUT THE FIRST PROGRAM SAYS {theirs}"))
        print(f"   1: {d1[0]:+.4f} [{d1[1]:+.4f}, {d1[2]:+.4f}]  2: {d2[0]:+.4f} [{d2[1]:+.4f}, {d2[2]:+.4f}]  3: " + "; ".join(f"{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]" for d in d3))
    counts = all(z[k, s, "x"]["taken"].tolist() == [q[0] for q in taken[f"{k}_{s}"]] for k in KINDS for s in SEEDS)
    print("largest distance, one network: " + ", ".join(f"{k} {v:.1e}" for k, v in far.items()) + f"; means and intervals {worst:.1e}; the same number of directions taken out: {counts}")
    (HERE / "results/recount.json").write_text(json.dumps(out, indent=1))
    print("RECOUNT AGREES" if max(*far.values(), worst) <= .002 and all(words) and counts else "RECOUNT DIFFERS")


if __name__ == "__main__":
    {"count": lambda: count(int((sys.argv[2:] or [6])[0])), "compare": compare}[sys.argv[1]]()
