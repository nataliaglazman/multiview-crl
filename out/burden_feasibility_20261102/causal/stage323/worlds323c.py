"""Stage 323, part 3: can the word tell with one scan? Part 2's made-up pairs (worlds323b.world: the real numbers of people and units, about 40
directions in use, three seeds a code), each scan's 512 numbers read alone and the two biases averaged; the job's own estimator on 6 measures
and 20 studies, with 3 of the reader's 7 kernel widths.

  same     the same content laid out alike: no difference may be found
  misses   a third of the directions hold nothing of what the other code holds: the rival must leave more bias
  tenth    only a tenth of the directions do: a small gap, to see where the line of .02 falls

  python worlds323c.py run OUT.json SEED
  python worlds323c.py say OUT.json...
"""
import json
import sys
import time

import numpy as np

import codes323 as Q
import worlds323b as V
import ways323 as M

RIVALS = ("same", "misses", "tenth")


def world(seed):
    m, codes = V.world(seed)
    r = np.random.default_rng([3233, seed])
    other = codes["other"]
    codes["tenth"] = []
    for x in other:
        scans = []
        for part in (x[:, :512], x[:, 512:]):
            a, b, c = np.linalg.svd(part - part.mean(0), full_matrices=False)
            gone = np.random.default_rng([3234, seed]).random(len(b)) < 0.1  # the same ranks in every code; in their place someone else's values
            a = np.where(gone, a[r.permutation(len(a))], a)
            scans.append((a * b) @ c)
        codes["tenth"].append(np.hstack(scans))
    return m, {k: codes[k] for k in ("other", *RIVALS)}


def one(seed):
    import worlds318
    from threadpoolctl import threadpool_limits

    t = time.time()
    with threadpool_limits(limits=1):
        worlds318.thin()
        m, codes = world(seed)
        names, held = [f"pair_{seed}_{j}" for j in range(V.J)], np.arange(V.N) >= V.TRAIN
        got = {k: [[M.estimate(x[:, s], m, names, held, seed, V.K) for s in (slice(0, 512), slice(512, None))] for x in v] for k, v in codes.items()}
    bias = {k: np.array([(p[2] + q[2]) / 2 for p, q in v]) for k, v in got.items()}
    out = {"seed": seed, "read": {k: float(np.mean([1 - g[1][0].mean() for pair in v for g in pair])) for k, v in got.items()}}
    for kind in RIVALS:
        v = Q.versus({kind: bias[kind][:, 2].mean(2)}, bias["other"][:, 2].mean(2))
        out[kind] = {"delta": v["delta"], "word": Q.word(v, 0.02), "bias": [v["rival"][0], v["other"][0]]}
    return {**out, "seconds": time.time() - t}


def say(files):
    x = [json.load(open(f)) for f in files]
    print(f"{len(x)} data sets, {np.mean([v['seconds'] for v in x]):.0f} s each; reads from one scan " + ", ".join(f"{k} {np.mean([v['read'][k] for v in x]):.3f}" for k in ("other", *RIVALS)))
    for kind in RIVALS:
        d, words = np.array([v[kind]["delta"] for v in x]), [v[kind]["word"] for v in x]
        print(f"  {kind:7s} bias {np.mean([v[kind]['bias'][0] for v in x]):.3f} against {np.mean([v[kind]['bias'][1] for v in x]):.3f}; delta {d[:, 0].mean():+.3f} ({d[:, 0].min():+.3f} to {d[:, 0].max():+.3f}), half width {np.mean(d[:, 2] - d[:, 1]) / 2:.3f}: "
              + ", ".join(f"{w} {words.count(w)}" for w in ("more bias", "no clear difference", "less bias")))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        json.dump(one(int(sys.argv[3])), open(sys.argv[2], "w"), default=float)
    else:
        say(sys.argv[2:])
