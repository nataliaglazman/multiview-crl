import sys
from cal4 import *
def go(kind, q):
    r, study = np.random.default_rng([499, 1]), np.repeat(np.arange(4), W.sizes()[1])
    shared, own, new = W.patterns("same", r)
    c = W.coded(shared, own, new, "same", study, np.random.default_rng([499, "NPU".index(kind), 42]), 512, *q)
    x = E.answers([E.trainers(v.astype(np.float64), slice(0, N0)) for v in c], *layer(42)) if kind == "N" else list(c.astype(float))
    return f"{kind} {q}: 272 {agree_272(x)[0]:.3f}, new {agree_new([v[N0 + N1:] for v in x]):.3f}"
if __name__ == "__main__":
    from joblib import Parallel, delayed
    todo = [("N", q) for q in ((.1, .1), (.1, .2), (.2, .1), (0, .1))] + [("U", q) for q in ((.1, .1), (.15, .3), (.2, .2), (.1, .4))] + [("P", q) for q in ((1, .1), (1, 0.))]
    for s in Parallel(n_jobs=6, return_as="generator_unordered")(delayed(go)(*t) for t in todo): print(s, flush=True)
