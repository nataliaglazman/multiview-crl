"""Stage 318, part 2, made-up data only: can the split tell noisy learning from the wrong people? One measure, one scan, three seeds of each code,
982 people (272 held out), 512 units, 100 drawn studies, and stage 304's reader with three of its seven kernel widths. Both worlds have the real one-scan reads
(regional about .65, whole-brain about .54).

  spread    the regional code holds the measure in 16 regions, a sixteenth in each; the whole-brain code holds it in one place
  extremes  both codes hold it in one place; the regional code is better only for people more than 1 SD from the mean
  heavy     a control for "mostly the rest": both codes hold a logarithm, but the measure is the heavy-tailed value itself (as lesion volume would
            be without the logarithm). 16 units of the regional code also show how far a person lies above the level that 7% pass, where the
            treatment has levelled off; for everyone else the two codes are alike
  python worlds318.py run OUT.json WORLD FIRST LAST        python worlds318.py say OUT.json...
"""
import json
import sys
import time

import numpy as np

N, HELD, SEEDS = 982, np.arange(982) >= 710, 3
ERRORS = {"heavy": {"whole_error": 0.45, "far_error": 1.5}}


def units(r, latents, n_units):
    return np.tanh(latents @ (r.standard_normal((latents.shape[1], n_units)) / np.sqrt(latents.shape[1])) + 0.3 * r.standard_normal(n_units)) + 0.25 * r.standard_normal((N, n_units))


def world(name, seed, seeds=SEEDS, local_error=0.48, far_error=0.30, whole_error=0.77):
    """The measure and {(code, seed): (people, units)}. A code's seeds share .8 of the variance of its errors, as in stage 304's made-up data."""
    r = np.random.default_rng([318, seed, name == "spread", *([2] if name == "heavy" else [])])
    local = r.standard_normal((N, 16))
    m, z = local.sum(1) / 4, r.standard_normal((N, 24))
    held_in_code, above = m, np.zeros(N)
    if name == "heavy":
        m = np.exp(1.2 * m)
        above = np.maximum(m - np.exp(1.2 * 1.5), 0) / m.std()
        m = (m - m.mean()) / m.std()
    shared = lambda size, own: np.sqrt(0.8) * own + np.sqrt(0.2) * r.standard_normal(size)
    whole, regional, extreme = r.standard_normal(N), r.standard_normal((N, 16)), (np.abs(m) > 1) & (name != "heavy")
    nuisance, out = r.standard_normal((16, N, 6)), {}
    for s in range(seeds):
        out["R", s] = units(r, np.c_[held_in_code + whole_error * shared(N, whole), shared(z.shape, z)], 512)
        if name == "spread":
            out["E", s] = np.hstack([units(r, np.c_[local[:, j] + local_error * shared(N, regional[:, j]), shared((N, 6), nuisance[j])], 32) for j in range(16)])
        else:
            out["E", s] = units(r, np.c_[held_in_code + np.where(extreme, far_error, whole_error) * shared(N, whole), shared(z.shape, z)], 512)
            if name == "heavy":
                out["E", s][:, :16] = (above + far_error * r.standard_normal(N))[:, None] + 0.25 * r.standard_normal((N, 16))
    return m[:, None], out


def thin():
    """Three of the reader's seven kernel widths, to save time; its penalties are unchanged."""
    import score260

    score260.GRIDS["wide"] = {**score260.GRIDS["wide"], "gammas": (1 / 16, 1 / 4, 1.0)}


def together(x, m, name, k):
    """bias304.estimate and why318.clean on one code in one pass (the reader treats every target on its own): found, clean, unread, price."""
    import bias304 as F
    import code_to_code as T
    import core281 as C

    m = (m - m.mean(0)) / m.std(0)
    a, y = F.studies(m[:, 0], name, k)
    g, w = 0.1 + 0.8 / (1 + np.exp(-m)), F.weights(int(HELD.sum()), C.BOOT_SEED_FS)
    p = C.cross_predict(x, np.hstack([m, a, y, g, m + g]), T.fold_list(N), F.reader)[1]["kernel"]
    bias = lambda pa, py: F.left(w, (a - pa)[HELD], (y - py)[HELD]).mean(1)
    return (bias(p[:, 1 : 1 + k], p[:, 1 + k : 1 + 2 * k]), bias(p[:, [1 + 2 * k]], p[:, [2 + 2 * k]]), F.unread(w, m[HELD], p[HELD, :1])[:, 0],
            F.price(w, a[HELD], y[HELD]).mean(1))


def one(name, seed, k=100):
    import why318 as W
    from threadpoolctl import threadpool_limits

    t = time.time()
    with threadpool_limits(limits=1):
        thin()
        m, codes = world(name, seed, **ERRORS.get(name, {}))
        side = {}
        for c in "ER":
            found, clean, unread, price = (np.array(v) for v in zip(*(together(codes[c, s], m, f"made_up_{seed}", k) for s in range(SEEDS))))
            side[c] = {"found": found, "clean": clean, "rule": price * unread, "price": price, "unread": unread}
    d = W.split(side["E"], side["R"])
    return {"world": name, "seed": seed, "reads": {c: float(np.median(1 - side[c]["unread"][:, 0])) for c in "ER"}, **d, "word": W.word(*d["delta"]["noise minus rest"][1:]), "seconds": time.time() - t}


def tune(name, **kw):
    """The reads of one seed of each code with noise-free targets, to set the worlds' errors."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        thin()
        m, codes = world(name, 1, 1, **kw)
        print(name, kw, {c: round(1 - float(together(x, m, "tune", 1)[2][0]), 3) for (c, _), x in codes.items()}, flush=True)


def say(files):
    rows = [x for f in files for x in json.load(open(f))]
    for name in ("spread", "extremes", "heavy"):
        t = [x for x in rows if x["world"] == name]
        if not t:
            continue
        g = lambda k: np.array([x["delta"][k] for x in t])
        print(f"{name}: {len(t)} data sets; reads regional {np.mean([x['reads']['E'] for x in t]):.3f}, whole-brain {np.mean([x['reads']['R'] for x in t]):.3f}; {np.mean([x['seconds'] for x in t]):.0f} s each")
        for k in ("rule", "clean", "found", "shortfall", "noise", "rest", "noise minus rest"):
            v = g(k)
            print(f"  {k:17s} {v[:, 0].mean():+.3f} (SD over data sets {v[:, 0].std():.3f}, interval +-{(v[:, 2] - v[:, 1]).mean() / 2:.3f})")
        for w in ("mostly noisy learning", "mostly the rest", "both, or unclear"):
            print(f"    {w}: {sum(x['word'] == w for x in t)} of {len(t)}")


if __name__ == "__main__":
    if sys.argv[1] == "say":
        say(sys.argv[2:])
    elif sys.argv[1] == "tune":
        tune(sys.argv[2], **{k: float(v) for k, v in (x.split("=") for x in sys.argv[3:])})
    else:
        out, name, first, last = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        rows = []
        for seed in range(first, last + 1):
            rows.append(one(name, seed))
            json.dump(rows, open(out, "w"))
        print("RAN", name, first, last, flush=True)
