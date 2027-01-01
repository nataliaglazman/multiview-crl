"""python test_few.py : the pieces of few.py on small made-up data."""
import numpy as np

import few as F

rng = np.random.default_rng(0)
p50, p100 = F.picks(710, 50), F.picks(710, 100)
assert len(p50) == 50 and all(len(set(a)) == 50 and set(a) <= set(b) for a, b in zip(p50, p100)) and len(F.picks(710, 710)) == 1
seen = []
def spy(fit, held, y):
    seen.append((fit.copy(), y.copy()))
    return {"kernel": np.tile(y.mean(0), (len(held), 1))}
x, new, y, yn = rng.standard_normal((2, 60, 5)), rng.standard_normal((2, 30, 5)), rng.standard_normal((60, 4)), rng.standard_normal((30, 4))
idx = rng.integers(0, 30, (20, 30))
got, _ = F.one_run(x, new, y, yn, spy, idx, np.arange(4), (10, 60), 3)
assert len(seen) == 2 * (3 + 1 + 1) and all(np.allclose(f.mean(0), 0) for f, _ in seen)  # scaled on the picked people alone
w = F.picks(60, 10, 3)[0]
assert np.array_equal(seen[0][1], y[w]) and np.array_equal(seen[4][0], seen[3][0]) and not np.array_equal(seen[4][1], y)  # the check shuffles labels only
full = np.mean([(1 - ((yn - y.mean(0)) ** 2).sum(0) / ((yn - yn.mean(0)) ** 2).sum(0)).mean()])
assert abs(got[60][0] - full) < 1e-12 and got[60][1].shape == (20,)

def world(con, auto):
    """con, auto: scores by size; three runs with a little spread."""
    make = lambda q, t: {s: {k: (v + .001 * s, np.full(50, v) + .002 * np.random.default_rng([t, s, i]).standard_normal(50)) for i, (k, v) in enumerate(zip(F.SIZES, q))} for s in range(3)}
    return F.one_set(make(con, 1), make(auto, 2))
auto = (.03, .08, .12, .17, .21, .25)
flat, more, same = world((.05, .11, .16, .22, .26, .30), auto), world((.09, .16, .20, .23, .26, .28), auto), world(auto, auto)
low = world((.0, .01, .16, .22, .26, .30), (-.1, -.05, .12, .17, .21, .25))
r = F.read([flat, flat]); assert r["1 better"] and not r["3 larger"] and r["2 saved"] == 400, r
r = F.read([more, more]); assert r["3 larger"] and "larger" in r["words"], r
r = F.read([more, same]); assert not r["1 better"] and r["2 saved"] is None and r["words"] == "No claim about few labelled people", r
assert F.read([low, flat])["sizes used"] == [100]
assert F.side({"point": -.03, "interval": [-.04, -.02], "pairs": [-.03]}, .02) == -1
print("all pass")
