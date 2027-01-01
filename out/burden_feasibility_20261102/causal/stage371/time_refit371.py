"""Stage 371, Part B: time at full size, on made-up numbers (982 people, 512 units, 253 measures, 2 codes, 3 runs, 2 scans).   python time_refit371.py OUT.json"""
import json, sys, time
import numpy as np
import refit371 as E

F, X = E.F, E.X
r = np.random.default_rng(7)
n, held = 982, np.arange(982) >= 710
z = r.standard_normal((n, 60)) * np.exp(-np.arange(60) / 25)
y = z @ r.standard_normal((60, 253)) * .35 + r.standard_normal((n, 253))
def code(noise, k):
    q = np.random.default_rng(k)
    return np.tanh(z @ q.standard_normal((60, 512)) * .2) + noise * q.standard_normal((n, 512))
out, t0 = {}, time.time()
t = E.studies(y, X.NAMES, E.STUDIES)
count = E.drawn_people(0, held)
out["studies"] = time.time() - t0
times = []
for k in range(2):
    t0 = time.time(); E.refitted(code(1 + k, k), count, held, *t); times.append(time.time() - t0)
out["one code, one run, one scan"], out["distinct people"] = times, int((count > 0).sum())
out["one resample"] = out["studies"] + 12 * float(np.mean(times))
print(out, flush=True)
# Part A's own estimator on the original people, against this reader: every measure of one code
one, names = np.ones(n, int), X.NAMES[:14]
t0 = time.time(); want = E.M.estimate(code(1, 0), y[:, :14], names, held, 5)[2][E.M.WAYS.index(E.M.GENTLE), 0]; out["Part A, 14 measures"] = time.time() - t0
full = E.studies(y[:, :14], names, F.K)
got = E.refitted(code(1, 0), one, held, *full).reshape(14, F.K).mean(1)
out["full size: largest distance to Part A, one measure"] = float(np.abs(got - want).max())
# how much of the spread comes from 20 studies instead of 100: people drawn again, nothing fitted again (as in Part A), the 14 measures
w = F.weights(int(held.sum()), 5)
def spread(x):
    a, b = full[0].copy(), full[1].copy()
    for h in E.T.fold_list(n):
        fit = np.setdiff1d(np.arange(n), h); q = E.Reader(x[fit], np.ones(len(fit)), x[h]).predict(full[0][fit], full[1][fit]); a[h] -= q[0]; b[h] -= q[1]
    return F.left(w, a[held], b[held]).reshape(len(w), 14, F.K)
d = spread(code(2, 1)) - spread(code(1, 0))
out["SD of the gap, 14 measures, 20 and 100 studies"] = [float(d[1:, :, :k].mean((1, 2)).std()) for k in (20, 100)]
json.dump(out, open(sys.argv[1], "w")); print(out)
