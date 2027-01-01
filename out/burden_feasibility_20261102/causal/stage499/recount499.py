"""Stage 499 counted again (RULES.md, gate 5). Written before any number of the stage existed, without score499.py's code or that of the programs it calls (score492, other492, align474). Codes and joins are made again from the networks' own
files by stage 492's second programs (recount492.py, recount492b.py, as they are), which also give study means, straight lines, the curved step and the volumes; the lines between the scan types and a part of a trip are recount481.py's.
New here: the other scan type's reader, its left-out errors from the inverse matrix itself, the gate on ADNI's 272 people, the one strength, R2 in every draw, and the words.
Shared: who the people are, their folds and draws, the five parts of the 431, the penalties' grid, the weights of the measures. Not counted again: what has no word (P, U and E, groups of volumes, single studies) and the exchanged people.
  python recount499.py B A O [JOBS]     B: stage 492b's folder, where the new people's codes are; A: adni; O: this stage's folder"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.spatial.distance import cdist

import recount492b as Q   # reads B and A from the command line

R, C, S, W = Q.R, Q.C, Q.R.S, Q.R.C
A, p, SEEDS, T = Q.A, Q.p, tuple(Q.R.AFTER), Q.R.C.T
SETS = [f"NP{s}_{t}" for t in T for s in SEEDS] + [f"NP{s}_fixed" for s in SEEDS] + [f"{k}{s}_0" for k in ("NN", "N") for s in SEEDS]


def everybody(name):
    """Both scan types' numbers of ADNI's 1,552 people, then of the new people; how many were trained on, and how many are ADNI's."""
    ids = np.load(A / "stage384/ids.npy").astype(str).tolist()
    with np.load(A / R.REGIONS["P"].format(42)) as d:
        first = len(d["ids_train"])
    return R.side_by_side(A, name, ids, Q.fresh), first, len(ids)


def walked(x, first, ask, trips):
    """Everybody's numbers after each number of trips: lines from the first people, their penalties from the people in `ask`."""
    train = np.arange(first)
    z = [S.alike(v, train) for v in x]
    (a, b), c = W.lines(z, train, ask) if any(trips) else ((None, None), None)
    return [[z[0] @ W.there_and_back(a, b, c, t), z[1] @ W.there_and_back(b, a, c.T, t)] if t else z for t in trips]


def missed(x, a, b):
    """Misses and spread of each scan type's numbers for the people of b, told from the other's by a straight line learned from a: (2, 2, people of b)."""
    q, out = [S.alike(v, a) for v in x], np.empty((2, 2, len(b)))
    for v in (0, 1):
        g, _ = S.straight(q[1 - v], q[v], a, b, lambda s: s[0] ** 2 * 10.0 ** np.linspace(-7, 1, 25))
        out[:, v] = ((q[v][b] - g) ** 2).sum(1), (q[v][b] ** 2).sum(1)
    return out


def within(name):
    """Agreement in the 431 people after each number of trips: the step's penalties and the line from four parts, judged on the fifth."""
    x, first, n = everybody(name)
    x, trips = x[:, :n], T if name[:2] == "NP" else (0,)
    part, miss = np.random.default_rng(499).permutation(n - first) % 5, np.zeros((len(trips), 2, 2))
    for f in range(5):
        a, b = first + np.flatnonzero(part != f), first + np.flatnonzero(part == f)
        for i, z in enumerate(walked(x, first, a, trips)):
            miss[i] += missed(z, a, b).sum(2)
    return (1 - miss[:, 0] / miss[:, 1]).mean(1)


def swapped(mine, theirs, ask, y, share):
    """Learned on `mine`, one scan type's codes of the fitting people, and used on `ask`, the other scan type's codes of others. Every measure takes the settings with which each fitting person, when left out, is read best from `theirs`, their other scan type's code.
    With G the inverse of (products + penalty): leaving person i out changes the weights by G's column i times d_i. share: a person's part in the means that are out."""
    def inverse(k, q):
        g, bad = dpotrf(k + q * np.eye(len(k)), lower=1)
        g, worse = dpotri(g, lower=1)
        if bad or worse:
            raise SystemExit("a matrix has no inverse")
        return np.tril(g) + np.tril(g, -1).T

    def way(k, seen, new, y, q, share):
        g = inverse(k, q)
        a, under = g @ y, q * np.diag(g) - share
        C.lowest[0] = float(np.minimum(C.lowest[0], under.min()))
        return (seen @ a - ((seen * g).sum(1) * q / under)[:, None] * a), new @ a, a

    everyone, best, k = np.arange(y.shape[1]), None, [x @ mine.T for x in (mine, theirs, ask)]
    for q in C.GRID:
        told, new, a = way(*k, y, q, share)
        gone = (y - told) / (1 - share)[:, None]
        best = [gone, new, a] if best is None else [np.where((gone**2).sum(0) < (best[0] ** 2).sum(0), i, j) for i, j in zip((gone, new, a), best)]
    line, found, a = best
    left, tries = y - k[0] @ a, []
    near, other, far = (cdist(x, mine, "sqeuclidean") / mine.shape[1] for x in (mine, theirs, ask))
    for wide in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        k = [np.exp(-wide * d) for d in (near, other, far)]
        for q in (1e-3, 1e-2, 1e-1, 1, 10, 100):
            told, new, _ = way(*k, left, q, 0.0)
            tries.append((((line - told) ** 2).sum(0), new))
    pick = C.finite(np.array([e for e, _ in tries])).argmin(0)
    return found + np.stack([x for _, x in tries])[pick, :, everyone].T


def in_adni(name, t):
    """Gate 2 again: a join after t trips in ADNI's 272 people, from the networks' own files, with stage 492's step in each fold."""
    rows, held, y, folds, weight, draws = W.shared(A / "stage492")
    code = R.side_by_side(A, name, np.load(A / "stage384/ids.npy").astype(str).tolist())[:, rows]
    train, new, y = np.flatnonzero(~held), np.flatnonzero(held), (y - y.mean(0)) / y.std(0)
    z, miss, guess = [S.alike(c, train) for c in code], np.zeros((2, 2, len(held))), np.zeros((2, *y.shape))
    for fit, out in folds:
        a, b, c = np.intersect1d(new, fit), np.intersect1d(new, out), z
        if t:
            (s0, s1), between = W.lines(z, train, a)
            c = [z[0] @ W.there_and_back(s0, s1, between, t), z[1] @ W.there_and_back(s1, s0, between.T, t)]
        miss[..., b] = missed(c, a, b)
        c, mean = [S.alike(x, fit) for x in c], y[fit].mean(0)
        for v in (0, 1):
            guess[v][b] = mean + swapped(c[v][fit], c[1 - v][fit], c[1 - v][b], y[fit] - mean, np.full(len(fit), 1 / len(fit)))
    miss = miss[..., new]
    return {"agree": np.array([np.mean([1 - miss[0, v, d].sum() / miss[1, v, d].sum() for v in (0, 1)]) for d in draws]), "swap": sum(S.explained(y[new], g[new], draws) @ weight for g in guess) / 2}


def reading(piece, trips):
    """In every draw of people: R2 of the volumes with the usual reader and with the one that learned on the other scan type (both ways, mean), both kinds alike, and the agreement of the two scan types."""
    name, how = piece.split("_")
    if how == "0":
        x = Q.code_of(name)
    else:
        x, first, n = everybody(name)
        x = [v[n:] for v in walked(x, first, np.arange(first, n), [trips if how == "fixed" else float(how)])[0]]
    C.lowest[0] = np.inf
    seen, pred, miss, wide = np.zeros(p.y.shape), np.zeros((3, *p.y.shape)), np.zeros((2, 2, len(p.study))), x[0].shape[1]
    for fit, out in p.folds:
        z = [C.centred(v, fit) for v in x]
        z = [C.centred(v / v[fit].std(0), fit) for v in z]
        t = C.volumes(fit)
        t = t / t[fit].std(0)
        seen[out] = t[out]
        share = np.array([1 / (p.study[fit] == j).sum() for j in p.study[fit]])
        pred[0][out] = C.guess(z[0] @ z[0].T + z[1] @ z[1].T, 2 * wide, fit, out, t[fit], C.GRID, ("left out",))["left out"]
        for v in (0, 1):
            miss[:, v, out] = ((z[v][out] - Q.across(z[1 - v], z[v], fit, out)) ** 2).sum(1), (z[v][out] ** 2).sum(1)
            pred[1 + v][out] = swapped(z[v][fit], z[1 - v][fit], z[1 - v][out], t[fit], share)
    got = []
    for w in p.weight:
        total = 0
        for g in C.groups:
            y, u = seen[g], w[g][:, None]
            total = total + (u * (y - (u * y).sum(0) / max(u.sum(), 1)) ** 2).sum(0)
        r2 = [1 - (w[:, None] * (seen - q) ** 2).sum(0) / total for q in pred]
        got.append([np.mean([x[p.kind == k].mean() for k in np.unique(p.kind)]) for x in r2])
    got = np.array(got)
    agree = np.array([np.mean([1 - w @ miss[0, v] / (w @ miss[1, v]) for v in (0, 1)]) for w in p.weight])
    if not (np.isfinite(got).all() and np.isfinite(agree).all()):
        raise SystemExit(f"{piece} is not finite")
    return {"agree": agree, "read": got[:, 0], "swap": got[:, 1:].mean(1), "lowest": C.lowest[0]}


def word(usual, other):
    """Both halves of a question in one word."""
    if usual is None:
        return "OUT OF REACH"
    v, lo, _, each = other
    if v >= .0075 and lo > 0 and all(c > 0 for c in each):
        return R.says(usual)
    if v < .0075 and other[2] < .015:
        return "NOTHING TO ADD"
    return "CAN'T TELL" if R.says(usual) == "ADDS" else R.says(usual)


def keeps(d):
    return "KEEPS THE AGREEMENT" if d[1] > -.015 else "LOSES AGREEMENT" if d[2] < -.015 else "CAN'T TELL"


def last(one, three, agreement):
    if one == "NOTHING TO ADD":
        return "NOT SHOWN IN FOUR OTHER STUDIES"
    if one != "ADDS":
        return "CAN'T TELL"
    return "THE PARCELS ADD SHARED DETAIL IN FOUR OTHER STUDIES TOO" + (", AND ONE FIXED STEP IS ENOUGH" if three == "ADDS" and agreement == "KEEPS THE AGREEMENT" else "")


def main():
    from joblib import Parallel, delayed

    import recount499 as me

    O, jobs = Path(sys.argv[3]), int(sys.argv[4]) if sys.argv[4:] else 4
    said, chosen, gate = (json.loads((O / f"{f}.json").read_text()) for f in ("answer", "strength", "gate"))
    todo = [(f"NP{s}", t) for t in T for s in SEEDS] + [(f"NN{s}", 0) for s in SEEDS]
    old = dict(zip(todo, Parallel(n_jobs=jobs, batch_size=1)(delayed(me.in_adni)(*q) for q in todo)))
    known = [R.same_agreement([old[f"NP{s}", t] for t in T], [old[f"NN{s}", 0]], "swap") for s in SEEDS]
    known = None if any(g is None for g in known) else R.three(known)
    seen = known is not None and known[0] >= .0075 and known[1] > 0 and all(c > 0 for c in known[3])
    gone = max([abs(float(x[k][0]) - gate["values"][f"{n}|{t}"][q]) for (n, t), x in old.items() for k, q in (("agree", "agree"), ("swap", "other|both kinds"))] + ([np.inf] if known is None else [abs(i - j) for i, j in zip((*known[:3], *known[3]), (*gate["same agreement"][:3], *gate["same agreement"][3]))]))
    print("on ADNI's 272 people, N+P minus N+N' at the same agreement, the other scan type's reader: " + ("out of reach" if known is None else f"{known[0]:+.4f} [{known[1]:+.4f}, {known[2]:+.4f}]") + f" {'SEEN' if seen else 'not SEEN'}, the first program {gate['word']}; largest distance {gone:.1e}")
    names = [f"{k}{s}" for k in ("NP", "NN") for s in SEEDS]
    inside = dict(zip(names, Parallel(n_jobs=jobs, batch_size=1)(delayed(me.within)(n) for n in names)))
    path, goal = sum(inside[f"NP{s}"] for s in SEEDS) / 3, sum(inside[f"NN{s}"][0] for s in SEEDS) / 3
    trips = float(W.reach([goal], [{"agree": [q], "read": [t]} for q, t in zip(path, T)])[0])
    trips = T[-1] if np.isnan(trips) else round(trips, 2)
    got = dict(zip(SETS, Parallel(n_jobs=jobs, batch_size=1)(delayed(me.reading)(n, trips) for n in SETS)))
    theirs = {"agree": "agree", "read": "read|both kinds", "swap": "other|both kinds"}
    far = max(abs(float(got[n][k][0]) - said["values"][n][q]) for n in SETS for k, q in theirs.items())
    d, first, words = {}, {}, {}
    for q, k, there in (("1", "NN", "NN"), ("2", "N", "N")):
        for what in ("read", "swap"):
            gaps = [R.same_agreement([got[f"NP{s}_{t}"] for t in T], [got[f"{k}{s}_0"]], what) for s in SEEDS]
            d[q, what], first[q, what] = None if any(g is None for g in gaps) else R.three(gaps), (said["same agreement"][there] or {}).get(theirs[what])
    for what in theirs:
        d["3", what], first["3", what] = R.three([got[f"NP{s}_fixed"][what] - got[f"NN{s}_0"][what] for s in SEEDS]), said["finished"]["NN"][theirs[what]]
    for q in "123":
        words[q] = word(d[q, "read"], d[q, "swap"])
    words["3, agreement"] = keeps(d["3", "agree"])
    words["what follows"] = last(words["1"], words["3"], words["3, agreement"])
    apart = 0.0
    for k, mine in d.items():
        if (mine is None) != (first[k] is None):
            apart = np.inf
        elif mine:
            apart = max(apart, *(abs(i - j) for i, j in zip((*mine[:3], *mine[3]), (*first[k][:3], *first[k][3]))))
        print(f"{k[0]}, {k[1]}: " + ("out of reach" if mine is None else f"{mine[0]:+.4f} [{mine[1]:+.4f}, {mine[2]:+.4f}]"))
    print("; ".join(f"{k}: {v}, the first program {said['words'][k]}" for k, v in words.items()))
    print(f"trips chosen on ADNI {trips}, the first program {chosen['trips']}; largest distance, one value {far:.1e}, differences and intervals {apart:.1e}; smallest denominator {min(x['lowest'] for x in got.values()):.1e}")
    print("RECOUNT AGREES" if seen and gate["word"] == "SEEN" and max(far, apart, gone) <= .002 and abs(trips - chosen["trips"]) < .015 and words == said["words"] else "RECOUNT DIFFERS")


if __name__ == "__main__":
    main()
