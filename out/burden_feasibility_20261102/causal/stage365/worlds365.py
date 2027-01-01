"""Stage 365: can the two lines tell? Made-up people at the real size (982, of whom 272 held out; stage 323's worlds323b.world, both scans' 1,024 numbers,
three copies of a code), 84 made-up measures each with noise of its own size, stage 323's own `several` studies (50 a set) and reader with 3 of its 7
kernel widths. Nothing here comes from a real scan.

  right     the bias found, as the job reads it
  floor     the same number of drawn studies and resamples, but the bias is what the rule says plus only the chance in the drawn studies: the treatment
            and outcome are adjusted by the very predictions of u and v

  python worlds365.py run OUT.json SEED
  python worlds365.py say OUT.json...
"""
import json
import sys
import time
from unittest import mock

import numpy as np

import bias304 as F
import five365 as V5
import read365 as R
import studies323 as D
import ways323 as M
import worlds323b as V

J = 84


def world(seed):
    with mock.patch.object(V, "J", J), mock.patch.object(V, "RIVALS", ()):
        m, codes = V.world(5000 + seed)
    r = np.random.default_rng([365, seed])
    return D.unit(D.unit(m) + r.uniform(0, 1.3, J) * r.standard_normal(m.shape)), codes["other"]  # extra noise of a random size


def one(seed):
    import code_to_code as T
    import worlds318
    from threadpoolctl import threadpool_limits

    t = time.time()
    with threadpool_limits(limits=2):
        worlds318.thin()
        z, copies = world(seed)
        names, held = [f"five_{seed}_{j}" for j in range(J)], np.arange(V.N) >= V.TRAIN
        _, u, v, a, y = V5.sets(z, names, range(J))
        k, w = a.shape[1] // J, F.weights(int(held.sum()), seed)
        price, found, floor, share, share_u = V5.price(w, a[held], y[held], J), [], [], [], []
        for x in copies:
            got = D.adjust(x, {"several": (u, a, y)}, held, seed)["several"]
            s = V5.shares(x, u, v, held, seed)
            assert np.allclose(s["u"][0], got["unread"], atol=1e-9) and np.allclose(price, got["price"], atol=1e-9)
            pu, pv = np.zeros(u.shape), np.zeros(v.shape)
            for h in T.fold_list(V.N):
                fit = np.setdiff1d(np.arange(V.N), h)
                pu[h], pv[h] = M.fold_fits(*T.standardize(x[fit], x[h]), u[fit], u[fit], v[fit])[1]["as now"]
            # what the reader would say of treatment and outcome if it learned them without noise
            sa = np.array([np.polyfit(u[:, j], 0.1 + 0.8 / (1 + np.exp(-u[:, j])), 1) for j in range(J)])
            ha = np.repeat(sa[:, 1] + sa[:, 0] * pu, k, 1)
            hy = np.repeat(pv, k, 1) + ha
            floor.append(F.left(w, (a - ha)[held], (y - hy)[held]).reshape(len(w), J, k).mean(2))
            found.append(got["bias"][0]), share.append(s["both"][0]), share_u.append(s["u"][0])
    found, floor, share, share_u = map(np.array, (found, floor, share, share_u))
    return {"seed": seed, "right": R.read(found, price, share), "floor": R.read(floor, price, share), "u only": R.read(found, price, share_u), "seconds": time.time() - t}


def say(files):
    x = [json.load(open(f)) for f in files]
    print(f"{len(x)} data sets, {np.mean([v['seconds'] for v in x]):.0f} s each")
    for kind in ("right", "floor", "u only"):
        for v in x:
            r = v[kind]
            f = lambda q: f"{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]"
            print(f"  {kind:6s} miss {f(r['miss'])}, guess minus rule {f(r['better'])}, signed {f(r['signed'])}, correlation {r['correlation'][0]:.2f}; predicted {r['predicted %'][0]:.1f}, found {r['found %'][0]:.1f}: "
                  f"line 1 {'passes' if r['miss'][2] <= R.SMALL else 'no'}, line 2 {'passes' if r['better'][1] > 0 else 'no'}")


if __name__ == "__main__":
    json.dump(one(int(sys.argv[3])), open(sys.argv[2], "w")) if sys.argv[1] == "run" else say(sys.argv[2:])
