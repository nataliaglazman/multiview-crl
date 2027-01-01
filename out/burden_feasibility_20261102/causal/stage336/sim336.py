"""Stage 336's practice run on made-up codes (no ADNI data): the scan swap at the real sizes (710 people to fit, 272 new, 192 measures,
512 units, three runs a model, 1,000 resamples).   python sim336.py WORLD FIRST LAST OUT.jsonl
Each try draws new people, measures, codes. Content z is in both scan types, own[v] in scan type v only. A model holds z with its own
noise and own[v] at its own strength: what it holds of own[v] helps the same-scan score and is lost in the swap."""
import json
import sys
import time

import numpy as np

import swap336 as W

N_FIT, N_NEW, UNITS, MEASURES, Z, OWN, REST = 710, 272, 512, 192, 25, 10, 6
# world -> model -> (noise on z, strength of own[v])
WORLDS = json.load(open(__file__.replace("sim336.py", "worlds336.json")))


def draw(world, seed):
    rng, n = np.random.default_rng([336, seed]), N_FIT + N_NEW
    z, own = rng.standard_normal((n, Z)), rng.standard_normal((2, n, OWN))
    unit = lambda k: (lambda w: w / np.linalg.norm(w, axis=0))(rng.standard_normal((k, MEASURES)))
    part = rng.uniform(.5, .9, MEASURES)  # how much of a measure the scans show
    share, rest = world["own_share"], rng.standard_normal((n, REST)) @ unit(REST)  # what the scans do not show: mostly shared by many measures, as in a real table
    top = np.arange(1, Z + 1)[:, None] ** -1.0 * rng.standard_normal((Z, MEASURES))  # a few contents carry most measures
    seen = np.sqrt(1 - 2 * share) * z @ (top / np.linalg.norm(top, axis=0)) + np.sqrt(share) * (own[0] @ unit(OWN) + own[1] @ unit(OWN))
    y = np.sqrt(part) * seen + np.sqrt(1 - part) * (np.sqrt(.8) * rest + np.sqrt(.2) * rng.standard_normal((n, MEASURES)))
    models = {}
    for name in ("con", "auto"):
        noise, strength = world[name]
        models[name] = {}
        steady = rng.standard_normal((2, n, Z))  # error on z that every run of this model makes
        for s in W.SEEDS:
            code = []
            for v in range(2):
                inside = np.hstack([z + noise * (np.sqrt(.7) * steady[v] + np.sqrt(.3) * rng.standard_normal(z.shape)), strength * own[v]])
                mix = rng.standard_normal((Z + OWN, UNITS)) / np.sqrt(Z + OWN)
                bent = np.tanh(inside @ mix) + .3 * rng.standard_normal((n, UNITS))
                code.append(bent)
            models[name][s] = np.stack(code)
    return models, y


def one(world, seed, predict, idx):
    models, y = draw(world, seed)
    keep, got = np.arange(MEASURES), {}
    for name, runs in models.items():
        got[name] = {}
        for s, code in runs.items():
            sc = W.scores(W.one_run(code[:, :N_FIT], code[:, N_FIT:], y[:N_FIT], predict), y[N_FIT:], idx)
            got[name][s] = {way: W.means(*x, keep) for way, x in sc.items()}
    g = W.gaps(got["con"], got["auto"])
    return {"seed": seed, "same": {k: float(np.median([r["same"][0] for r in v.values()])) for k, v in got.items()},
            **{k: {"point": g[k]["point"], "interval": g[k]["interval"], "counts": W.counts(g[k])} for k in g}, "verdict": W.verdict(g)}


if __name__ == "__main__":
    import adni_anchors as A
    import core281 as C

    name, first, last, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    predict, idx = C.predict_k("wide"), A.boot_indices(N_NEW, seed=C.BOOT_SEED_FS)
    for seed in range(first, last):
        t = time.time()
        r = {"world": name, **one(WORLDS[name], seed, predict, idx)}
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(name, seed, f"{time.time() - t:.0f} s", {k: round(v, 3) for k, v in r["same"].items()}, "swapped", round(r["swapped"]["point"], 3), "loss", round(r["loss"]["point"], 3), r["verdict"], flush=True)
