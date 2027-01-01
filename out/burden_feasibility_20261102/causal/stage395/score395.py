"""Stage 395: the bias left by the four uncut public networks, both scans, gentler adjustment, one after the other (rules: RULES.md, second addition).

    python score395.py run OUT --o stage384's folder      Sf, Vf, Mf, Df -> OUT/bias_<name>.npz (price, bias, unread: resamples x 253; group averages)
It is stage 384's bias_part and stage 323's fold_fits with one thing left out: the usual adjustment, so the treatments' own settings are never searched. test395.py shows that the numbers are the same."""
import argparse
import os
import time
from pathlib import Path

import numpy as np

CODES = ("Sf", "Vf", "Mf", "Df")


def gentle_fits(kern, m, a, y):
    """fold_fits' "a tenth": the outcome's settings for both, every penalty times a tenth. Returns the measure's prediction, the treatments' and the outcomes'."""
    import score260
    import ways323 as M

    light, q = M.LIGHT[M.WAYS[1:].index(M.GENTLE)], m.shape[1]
    own, best, first = score260.kprime_columns(kern, np.hstack([m, y]), score260.GRIDS["wide"]["ridge"])
    settings, first = np.array([(width, penalty) for width in kern.kernels for penalty in kern.alphas])[best[q:]], first[q:]
    x_fit, x_held = kern.design_train[:, 1:], kern.design_test[:, 1:]
    s, u = np.linalg.eigh(x_fit @ x_fit.T)
    s, across, out = np.maximum(s, 0.0)[:, None], (x_held @ x_fit.T) @ u, []
    for t in (a, y):
        mean = t.mean(0)
        t = t - mean
        coef = u.T @ t / (s + first * light)
        p, resid = mean + across @ coef, t - u @ (s * coef)
        for width, (lam, vec, k_held) in kern.kernels.items():
            j = np.where(settings[:, 0] == width)[0]
            p[:, j] += k_held @ (vec @ ((vec.T @ resid[:, j]) / (lam[:, None] + settings[j, 1] * light)))
        out.append(p)
    return own[:, :q], out


def part(O, blocks, measures=None):
    import all371 as X
    import bias304 as F
    import read384 as R
    import score260

    p = R.people_of(O, "all")
    m, w = (p.y - p.y.mean(0)) / p.y.std(0), F.weights(int(p.held.sum()), p.seed)
    use = np.arange(m.shape[1]) if measures is None else np.asarray(measures)
    ks, wide = R.joined(O, blocks, "side", "all")
    kerns = [R.kernel_of(ks[f], wide[f], fit, out, score260.GRIDS["wide"]) for f, (fit, out) in enumerate(p.folds)]
    got = {k: np.zeros((len(w), len(use))) for k in ("price", "bias", "unread")}
    for c in np.array_split(np.arange(len(use)), max(1, len(use) // 14)):
        drawn = [F.studies(m[:, use[j]], X.NAMES[use[j]], F.K) for j in c]
        t, y = (np.hstack([d[i] for d in drawn]) for i in (0, 1))
        left, pm = (t.copy(), y.copy()), np.zeros((len(m), len(c)))
        for kern, (fit, out) in zip(kerns, p.folds):
            pm[out], fits = gentle_fits(kern, m[np.ix_(fit, use[c])], t[fit], y[fit])
            for i in (0, 1):
                left[i][out] -= fits[i]
        mean = lambda v: v.reshape(len(w), len(c), F.K).mean(2)
        got["price"][:, c] = mean(F.price(w, t[p.held], y[p.held]))
        got["bias"][:, c] = mean(F.left(w, left[0][p.held], left[1][p.held]))
        got["unread"][:, c] = F.unread(w, m[p.held][:, use[c]], pm[p.held])
    return got


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("run",)); q.add_argument("out", type=Path); q.add_argument("--o", type=Path, required=True)
    a = q.parse_args()
    import read384 as R
    for name in CODES:
        t = time.process_time()
        got = part(a.o, R.ARMS[name][0])
        assert all(np.isfinite(v).all() for v in got.values()), name
        new = a.out / f".{name}.npz"
        np.savez(new, **got); os.replace(new, a.out / f"bias_{name}.npz")
        print(f"FINISHED {name}: {(time.process_time() - t) / 60:.1f} core minutes, {time.process_time() / 60:.1f} in all", flush=True)
    print("ALL FOUR FINISHED", flush=True)
