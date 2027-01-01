"""Stage 371, Part B: one resample worked out a second way, on made-up people: the copies as rows, everybody's copies left out by hand, no leverage formula, sklearn's own ridge.
   python second371b.py TASK.npz INPUT_FLAGS   (run by the trial's driver; twelve measures, every code, scan, run, fold and study)"""
import argparse
from multiprocessing import get_context
import numpy as np
import refit371 as E
from sklearn.linear_model import Ridge
from score260 import GRIDS

g = GRIDS["wide"]
a = argparse.ArgumentParser()
a.add_argument("task")
for f in E.B.FLAGS: a.add_argument(f)
a = a.parse_args()
saved = np.load(a.task)
b = int(str(saved["name"])[1:])
reps, ids = {}, None
for k in E.KINDS: reps[k], ids = E.X.load(a.adni, k)
names, rows, y, held, _ = E.X.table(ids, a)
pick = [i for f in E.X.FAMILIES for i in [j for j, x in enumerate(E.X.LIST) if x["family"] == f][5:8]]
y = y[:, [names.index(E.X.NAMES[i]) for i in pick]]
m = (y - y.mean(0)) / y.std(0)
T, Y = [], []
for j, i in enumerate(pick):
    t, o = E.F.studies(m[:, j], E.X.NAMES[i], E.F.K); T.append(t[:, :20]); Y.append(o[:, :20])
T, Y = np.hstack(T), np.hstack(Y)
# the draw, made again from its seed, as a plain list of copies
r = np.random.default_rng([371, 2, b]); inside, outside = np.where(held)[0], np.where(~held)[0]
copies = np.sort(np.r_[r.choice(outside, len(outside)), r.choice(inside, len(inside))])
people = sorted(set(copies)); order = np.random.default_rng(E.T.FOLD_SEED).permutation(len(people))
fold = {people[i]: j for j, part in enumerate(np.array_split(order, 5)) for i in part}
at = np.array([fold[i] for i in copies])

def gauss(p, q, w): return np.exp(-w / p.shape[1] * ((p[:, None] - q[None]) ** 2).sum(2))

def one(job):
    kind, view, run = job
    x = E.P.columns(list(reps[kind].values())[run], view)[rows].astype(float)[copies]
    t, o, who = T[copies], Y[copies], copies
    rt, ro = t.copy(), o.copy()
    for j in range(5):
        fit, out = at != j, at == j
        mu, sd = x[fit].mean(0), x[fit].std(0); xf, xo, w = (x[fit] - mu) / sd, (x[out] - mu) / sd, who[fit]
        tf, of = t[fit], o[fit]
        err = np.zeros((len(g["ridge"]), of.shape[1]))
        for i in np.unique(w):
            for q, al in enumerate(g["ridge"]):
                err[q] += ((of[w == i] - Ridge(al).fit(xf[w != i], of[w != i]).predict(xf[w == i])) ** 2).sum(0)
        first = np.array(g["ridge"])[err.argmin(0)]
        resid = of - np.column_stack([Ridge(al).fit(xf, of[:, c]).predict(xf) for c, al in enumerate(first)])
        sets = [(ga, al) for ga in g["gammas"] for al in g["alphas"]]
        err = np.zeros((len(sets), of.shape[1])); K = {ga: gauss(xf, xf, ga) for ga in g["gammas"]}
        for i in np.unique(w):
            on, off = w != i, w == i
            for q, (ga, al) in enumerate(sets):
                k = K[ga]; err[q] += ((resid[off] - k[np.ix_(off, on)] @ np.linalg.solve(k[np.ix_(on, on)] + al * np.eye(on.sum()), resid[on])) ** 2).sum(0)
        best = err.argmin(0)
        for target, rest in ((tf, rt), (of, ro)):
            for c in range(of.shape[1]):
                fitted = Ridge(first[c] * .1).fit(xf, target[:, c]); ga, al = sets[best[c]]
                left = target[:, c] - fitted.predict(xf)
                rest[out, c] -= fitted.predict(xo) + gauss(xo, xf, ga) @ np.linalg.solve(K[ga] + al * .1 * np.eye(len(xf)), left)
    h = held[copies]
    mine = ((rt[h] * ro[h]).sum(0) / (rt[h] ** 2).sum(0) - 1).reshape(len(pick), 20).mean(1)
    return np.abs(mine - saved[f"{kind}_{view}"][run][pick]).max(), np.abs(mine).mean()

if True:
    jobs = [(k, h, s) for k in E.KINDS for h in E.VIEWS for s in range(3)]
    with get_context("fork").Pool(8) as pool: got = pool.map(one, jobs, chunksize=1)
    print("SECOND WAY, resample", b, ":", len(copies), "copies of", len(people), "people; largest distance over 12 runs x 12 measures", f"{max(q[0] for q in got):.1e}", "; mean bias", round(float(np.mean([q[1] for q in got])), 3))
