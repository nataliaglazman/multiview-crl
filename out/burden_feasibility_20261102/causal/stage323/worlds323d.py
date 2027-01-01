"""Stage 323, part 4: can each kind of study be adjusted for, and can the words tell? Parts 2 and 3's made-up pairs (worlds323c.world: the real
numbers of people and units, about 40 directions in use, three copies a code), one scan's 512 numbers, the job's own studies and estimator on 6
measures and 20 studies each, with 3 of the reader's 7 kernel widths.

  same     the same content laid out alike: neither may be ahead
  tenth    a tenth of the directions hold nothing of what the other code holds: a gap like the autoencoder's known one

And how often do equal codes look different, in the small study and in one of the old size (24 measures, both scans read alone and averaged)?

  python worlds323d.py run OUT.json SEED
  python worlds323d.py say OUT.json...
  python worlds323d.py equal OUT.json FIRST LAST
  python worlds323d.py equals OUT.json...
"""
import json
import sys
import time
from unittest import mock

import numpy as np

import bias304 as F
import codes323 as Q
import studies323 as D
import worlds323b as V
import worlds323c as U
from check318 import middle

RIVALS, K = ("same", "tenth"), 20


def one(seed):
    import worlds318
    from threadpoolctl import threadpool_limits

    t = time.time()
    with threadpool_limits(limits=1), mock.patch.object(F, "K", K):
        worlds318.thin()
        m, codes = U.world(seed)
        z, names, held = D.unit(m), [f"pair_{seed}_{j}" for j in range(V.J)], np.arange(V.N) >= V.TRAIN
        drawn = [D.studies(z, names, j) for j in range(V.J)]
        true = D.side_by_side([D.truth(z, names, j, d, held, seed) for j, d in enumerate(drawn)])
        got = {k: [D.estimate(x[:, :512], drawn, held, seed) for x in codes[k]] for k in ("other", *RIVALS)}
        blind = D.estimate(codes["other"][0][:, :512][np.random.default_rng(seed).permutation(V.N)], drawn, held, seed)
    out = {"seed": seed, "kinds": {}}
    for kind in D.KINDS:
        price = got["other"][0][kind]["price"][0].mean()
        bias = {k: np.array([g[kind]["bias"].mean(2) for g in v]) / price for k, v in got.items()}  # copies, ways, 1 + resamples
        v = {"price": price, "true": (true[kind]["bias"].mean(2)[:, 0] / price).tolist(), "blind": (blind[kind]["bias"].mean(2)[:, 0] / price).tolist(),
             "left": [middle(bias["other"][:, j])[0] for j in range(len(D.WAYS))], "read": {k: float(np.mean([1 - g[kind]["unread"][0].mean() for g in x])) for k, x in got.items()},
             "spread": [float(np.mean([g[kind]["spread"][j].mean() for g in got["other"]])) for j in range(len(D.WAYS))]}
        for rival in RIVALS:
            w = Q.versus({rival: bias[rival][:, 2]}, bias["other"][:, 2])
            v[rival] = {"delta": w["delta"], "word": D.word(w["delta"], w["pairs"])}
        out["kinds"][kind] = v
    return {**out, "seconds": time.time() - t}


def equal(seed):
    """Equal codes: in the small study three copies against three and one against three (plain components have one), in parts 1 to 3's study one."""
    import worlds318
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1), mock.patch.object(V, "J", 24), mock.patch.object(V, "RIVALS", ("same",)):
        worlds318.thin()
        m, codes = V.world(1000 + seed)
        z, held = D.unit(m), np.arange(V.N) >= V.TRAIN
        drawn, every = [F.studies(z[:, j], f"null_{seed}_{j}", 10) for j in range(24)], np.ones(int(held.sum()), bool)
        a, y = (np.hstack([d[i] for d in drawn]) for i in (0, 1))
        scans, got = (slice(0, 512), slice(512, None)), {}
        for k in ("other", "same"):
            got["small", k] = [[D.adjust(x[held][:, s], {"study": (z[held], a[held], y[held])}, every, seed)["study"] for s in scans] for x in codes[k]]
            got["old size", k] = [[D.adjust(x[:, s], {"study": (z, a, y)}, held, seed)["study"] for s in scans] for x in codes[k][: 3 if k == "other" else 1]]
    price = got["small", "other"][0][0]["price"][0].mean()
    bias = {k: np.array([(p["bias"] + q["bias"]).mean(2)[2] / 2 for p, q in v]) / price for k, v in got.items()}
    out = {"seed": seed}
    for name, size, rival in (("small, three", "small", 3), ("small, one", "small", 1), ("old size, one", "old size", 1)):
        v = Q.versus({"same": bias[size, "same"][:rival]}, bias[size, "other"])
        out[name] = {"delta": v["delta"], "word": D.word(v["delta"], v["pairs"])}
    return out


def equals(files):
    x = [v for f in files for v in json.load(open(f))]
    for name in ("small, three", "small, one", "old size, one"):
        d, w = 100 * np.array([v[name]["delta"] for v in x]), [v[name]["word"] for v in x]
        print(f"{len(x)} data sets, {name} against three: differences {d[:, 0].min():+.1f} to {d[:, 0].max():+.1f}, spread {d[:, 0].std(ddof=1):.2f}; half an interval {np.mean(d[:, 2] - d[:, 1]) / 2:.2f}, "
              f"it should be {1.96 * d[:, 0].std(ddof=1):.2f}; clear of 0: {int(((d[:, 1] > 0) | (d[:, 2] < 0)).sum())}; " + ", ".join(f"{k} {w.count(k)}" for k in ("still ahead", "not shown", "behind")))


def say(files):
    x = [json.load(open(f)) for f in files]
    print(f"{len(x)} data sets, {np.mean([v['seconds'] for v in x]):.0f} s each. In % of the bias with nothing adjusted")
    for kind in D.KINDS:
        v = [y["kinds"][kind] for y in x]
        mean = lambda pick: 100 * np.mean([pick(y) for y in v])
        print(f"{kind}: nothing adjusted {np.mean([y['price'] for y in v]):.3f}; the true measures leave {mean(lambda y: y['true'][2]):.1f} (as now {mean(lambda y: y['true'][0]):.1f}), a code that knows "
              f"nothing {mean(lambda y: y['blind'][2]):.1f}; the code leaves {mean(lambda y: y['left'][0]):.1f} as now, {mean(lambda y: y['left'][2]):.1f} gentler, {mean(lambda y: y['left'][3]):.1f} at a hundredth; "
              f"one study varies by {np.mean([y['spread'][0] for y in v]):.3f}, {np.mean([y['spread'][2] for y in v]):.3f}; reads " + ", ".join(f"{k} {np.mean([y['read'][k] for y in v]):.3f}" for k in v[0]["read"]))
        for rival in RIVALS:
            d, words = 100 * np.array([y[rival]["delta"] for y in v]), [y[rival]["word"] for y in v]
            print(f"  {rival:6s} rival minus code {d[:, 0].mean():+.1f} ({d[:, 0].min():+.1f} to {d[:, 0].max():+.1f}); the code is " + ", ".join(f"{w} {words.count(w)}" for w in ("still ahead", "not shown", "behind")))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        json.dump(one(int(sys.argv[3])), open(sys.argv[2], "w"), default=float)
    elif sys.argv[1] == "equal":
        json.dump([equal(s) for s in range(int(sys.argv[3]), int(sys.argv[4]) + 1)], open(sys.argv[2], "w"), default=float)
    else:
        {"say": say, "equals": equals}[sys.argv[1]](sys.argv[2:])
