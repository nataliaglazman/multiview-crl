"""Stage 323, part 2: can the words tell? Made-up pairs at the real numbers of people and units (two scans, about 40 directions in use, reads like the
whole-brain code's), three seeds a code, the job's own estimator on 6 measures and 20 studies, with 3 of the reader's 7 kernel widths. One code
against three rivals:

  same     the same content laid out alike (new noise and rotation): no difference may be found
  layout   the same content, but the weak directions weaker still: whatever is found is layout, not content
  misses   a third of the directions hold nothing of what the other code holds: the rival must leave more bias

  python worlds323b.py run OUT.json FIRST LAST
  python worlds323b.py say OUT.json...
"""
import json
import sys
import time

import numpy as np

import codes323 as Q
import ways323 as M
from check318 import middle

N, TRAIN, EXTRA, J, K = 982, 710, 411, 6, 20
RIVALS = ("same", "layout", "misses")


def world(seed):
    r = np.random.default_rng([3232, seed])
    lam = np.arange(1, 513.0) ** -0.93
    agree = np.maximum(0.3, 0.98 - 0.0015 * np.arange(512))
    z = r.standard_normal((N + EXTRA, 512))
    c = r.standard_normal((512, J)) * lam[:, None] ** 0.9
    m = np.sqrt(0.47) * (z @ (c / np.sqrt((c**2).sum(0)))) + np.sqrt(0.53) * r.standard_normal((N + EXTRA, J))
    rows = np.r_[np.arange(TRAIN), np.arange(TRAIN + EXTRA, N + EXTRA)]

    def codes(kind):
        size, hold = (lam**1.5 if kind == "layout" else lam), np.ones(512, bool)
        if kind == "misses":
            hold = r.random(512) >= 1 / 3
        own = np.where(hold, z, r.standard_normal(z.shape))
        scan = lambda: ((np.sqrt(agree) * own + np.sqrt(1 - agree) * r.standard_normal(z.shape)) * np.sqrt(size * 512 / size.sum())) @ np.linalg.qr(r.standard_normal((512, 512)))[0].T
        return [np.hstack([scan(), scan()])[rows] for _ in range(3)]

    return m[rows], {kind: codes(kind) for kind in ("other", *RIVALS)}


def one(seed):
    import worlds318
    from threadpoolctl import threadpool_limits

    t = time.time()
    with threadpool_limits(limits=1):
        worlds318.thin()
        m, codes = world(seed)
        names, held = [f"pair_{seed}_{j}" for j in range(J)], np.arange(N) >= TRAIN
        got = {k: [M.estimate(x, m, names, held, seed, K) for x in v] for k, v in codes.items()}
    bias, out = {k: np.array([g[2] for g in v]) for k, v in got.items()}, {"seed": seed, "read": {k: float(np.mean([1 - g[1][0].mean() for g in v])) for k, v in got.items()}}
    for kind in RIVALS:
        for w, way in ((0, "as now"), (2, "gentler")):
            p, q = bias[kind][:, w], bias["other"][:, w]
            v = Q.versus({kind: p.mean(2)}, q.mean(2))
            each = [Q.versus({kind: p[..., j]}, q[..., j]) for j in range(J)]
            out[f"{kind}; {way}"] = {"mean": v["delta"], "word": Q.word(v, 0.02), "each": [x["delta"][0] for x in each], "words": [Q.word(x, 0.06) for x in each],
                                     "bias": [float(middle(p.mean(2))[0]), float(middle(q.mean(2))[0])]}
    return {**out, "seconds": time.time() - t}


def say(files):
    x = [v for f in files for v in json.load(open(f))]
    print(f"{len(x)} data sets, {np.mean([v['seconds'] for v in x]):.0f} s each; reads " + ", ".join(f"{k} {np.mean([v['read'][k] for v in x]):.3f}" for k in ("other", *RIVALS)))
    for kind in RIVALS:
        for way in ("as now", "gentler"):
            v = [y[f"{kind}; {way}"] for y in x]
            d, each, words, single = np.array([y["mean"] for y in v]), np.array([y["each"] for y in v]).ravel(), [y["word"] for y in v], [w for y in v for w in y["words"]]
            print(f"  {kind:7s} {way:8s} bias {np.mean([y['bias'][0] for y in v]):.3f} against {np.mean([y['bias'][1] for y in v]):.3f}; mean of 6 (line .02): {d[:, 0].mean():+.3f} ({d[:, 0].min():+.3f} to {d[:, 0].max():+.3f}): "
                  + ", ".join(f"{w} {words.count(w)}" for w in ("more bias", "no clear difference", "less bias")) + f"; one measure (line .06): {each.mean():+.3f}, spread {each.std(ddof=1):.3f}: "
                  + ", ".join(f"{w} {single.count(w)}" for w in ("more bias", "no clear difference", "less bias")))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        done = []
        for s in range(int(sys.argv[3]), int(sys.argv[4]) + 1):
            done.append(one(s))
            json.dump(done, open(sys.argv[2], "w"), default=float)
    else:
        say(sys.argv[2:])
