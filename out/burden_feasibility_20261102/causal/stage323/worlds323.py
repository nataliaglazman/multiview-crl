"""Stage 323: can rule 1 give each of its answers? Made-up codes with two scans, at the real numbers of people and units, three seeds a code,
the job's own code (ways323.estimate) on 6 measures and 20 studies each, with 3 of the reader's 7 kernel widths.

  like the real one  about 75 directions in use; a measure's signal sits more in the strong directions but also in the weak ones, so that noise costs
                     what it cost the real regional code
  nothing to gain    the code is eight strong directions: nothing is held back and 64 numbers hold everything, so neither way may help or hurt
  compact            20 directions with signal, a little stronger than hundreds without: here fewer numbers must help

  python worlds323.py run OUT.json WORLD FIRST LAST
  python worlds323.py say OUT.json...
"""
import json
import sys
import time

import numpy as np

import ways323 as M
from check318 import ends, middle

N, TRAIN, EXTRA, J, K = 982, 710, 411, 6, 20
WORLDS = {"like": "like the real one", "nothing": "nothing to gain", "compact": "compact"}


def world(name, seed):
    """The measures (people, J) and three seeds of one two-scan code (training people first, then the rest, as in the bank), and the rows used."""
    r = np.random.default_rng([323, seed, list(WORLDS).index(name)])
    if name == "like":
        lam, r2 = np.arange(1, 513.0) ** -0.8, 0.60
        size = lam**0.65
    elif name == "nothing":
        lam, r2 = np.where(np.arange(512) < 8, 60.0, 0.06), 0.50
        size = (np.arange(512) < 8) * 1.0
    else:
        lam, r2 = np.where(np.arange(512) < 20, 5.0, 0.8), 0.62
        size = (np.arange(512) < 20) * 1.0
    lam, agree = lam * 512 / lam.sum(), np.maximum(0.3, 0.98 - 0.0015 * np.arange(512))
    z = r.standard_normal((N + EXTRA, 512))
    c = r.standard_normal((512, J)) * size[:, None]
    m = np.sqrt(r2) * (z @ (c / np.sqrt((c**2).sum(0)))) + np.sqrt(1 - r2) * r.standard_normal((N + EXTRA, J))
    turn = lambda: np.linalg.qr(r.standard_normal((512, 512)))[0].T
    scan = lambda: ((np.sqrt(agree) * z + np.sqrt(1 - agree) * r.standard_normal(z.shape)) * np.sqrt(lam)) @ turn()
    rows = np.r_[np.arange(TRAIN), np.arange(TRAIN + EXTRA, N + EXTRA)]
    return m[rows], [np.hstack([scan(), scan()]) for _ in range(3)], rows


def one(name, seed):
    import worlds318
    from threadpoolctl import threadpool_limits

    t = time.time()
    with threadpool_limits(limits=1):
        worlds318.thin()
        m, codes, rows = world(name, seed)
        names, held, got = [f"made_up_{name}_{seed}_{j}" for j in range(J)], np.arange(N) >= TRAIN, {}
        for k in (0, M.COMPACT):
            e = [M.estimate(M.fewer(x, TRAIN + EXTRA, k)[rows], m, names, held, seed, K) for x in codes]
            got[k] = {"bias": np.array([v[2].mean(2) for v in e]), "read": float(np.median([1 - v[1][0].mean() for v in e])), "spread": np.median([v[3].mean(1) for v in e], 0).tolist()}
    now, out = got[0]["bias"][:, 0], {"world": name, "seed": seed, "read": {k: v["read"] for k, v in got.items()}, "spread": got[0]["spread"], "now": ends(middle(got[0]["bias"][:, 0]))}
    for way, b in (("gentler", got[0]["bias"][:, M.WAYS.index(M.GENTLE)]), ("same settings", got[0]["bias"][:, 1]), ("64 numbers", got[M.COMPACT]["bias"][:, 0])):
        d = M.change(b, now)
        out[way] = {**d, "word": M.word_help(d)}
    return {**out, "seconds": time.time() - t}


def say(files):
    rows = [x for f in files for x in json.load(open(f))]
    for name, label in WORLDS.items():
        x = [v for v in rows if v["world"] == name]
        if x:
            print(f"{label}: {len(x)} data sets, {np.mean([v['seconds'] for v in x]):.0f} s each; reads {np.mean([v['read']['0'] for v in x]):.3f} (64 numbers {np.mean([v['read']['64'] for v in x]):.3f}); "
                  f"bias as now {np.mean([v['now'][0] for v in x]):.3f}; one study varies by {np.mean([v['spread'][0] for v in x]):.3f} as now, {np.mean([v['spread'][2] for v in x]):.3f} gentler")
            for way in ("gentler", "same settings", "64 numbers"):
                d = np.array([v[way]["delta"] for v in x])
                words = [M.word_help(v[way]) for v in x]
                print(f"  {way:14s} change {d[:, 0].mean():+.3f} (from {d[:, 0].min():+.3f} to {d[:, 0].max():+.3f}; interval +-{(d[:, 2] - d[:, 1]).mean() / 2:.3f}): "
                      + ", ".join(f"{w} {words.count(w)}" for w in ("it helps", "unclear", "it hurts")) + f" of {len(x)}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        out, name, first, last = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        done = []
        for s in range(first, last + 1):
            done.append(one(name, s))
            json.dump(done, open(out, "w"), default=float)
    else:
        say(sys.argv[2:])
