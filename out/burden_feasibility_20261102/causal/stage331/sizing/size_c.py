"""Weak spots: (boot) a plain bootstrap that repeats people; (shared) codes that hold mostly what the measures share; (skew) measures that are far from bell-shaped."""
import sys, time
import numpy as np
import size331 as Z
from size331 import *

def world_c(job):
    kind, seed, S, K = job
    rng = np.random.default_rng([3312, seed])
    m = rng.multivariate_normal(np.zeros(7), R, size=N)
    if kind == "skew":
        m = np.column_stack([m[:, 0], np.exp(.5 * m[:, 1]), np.exp(.8 * m[:, 2]), m[:, 3], -np.exp(-.4 * m[:, 4]), m[:, 5], m[:, 6]])
    m = (m - m.mean(0)) / m.std(0); held = np.arange(N) >= N - HELD
    sig, e_all, arms = {**SIG}, rng.normal(size=(N, 7)), {}
    if kind == "shared":  # three shared directions held well, each measure's own part faintly
        val, vec = np.linalg.eigh(R); top = vec[:, -3:]
        own = {"con|a": [3, .45, .8, 2.2, 4, 2.5, 4], "con|b": [3, .45, .8, 2.2, 4, 2.5, 4], "ae|a": [3, .45, 1.0, 3, 4.5, 3, 4]}
    for name in ("con|a", "con|b", "ae|a"):
        e_mod = rng.normal(size=(N, 7))
        for t in range(3):
            e = np.sqrt(.4) * e_all + np.sqrt(.2) * e_mod + np.sqrt(.4) * rng.normal(size=(N, 7))
            if kind == "shared":
                code = np.column_stack([m @ top + .4 * rng.normal(size=(N, 3)), m + e * np.array(own[name]), rng.normal(size=(N, 20))])
            else:
                code = np.column_stack([m + e * SIG[name.split("|")[0]], rng.normal(size=(N, 20))])
            arms[f"{name}|{t}"] = reads(code, m)[held]
    arms["true"] = m[held]
    sims = [simulate_tabular(m, seed=5000 * seed + s) for s in range(S)]
    z = np.array([np.column_stack([q.covariates, q.discovery_treatment, q.discovery_outcome])[held] for q in sims]); truth = np.array([q.adjacency for q in sims], bool)
    w = np.ones((K + 1, HELD)); take = HELD if kind == "boot" else 218
    for k in range(1, K + 1):
        w[k] = np.bincount(rng.integers(0, HELD, HELD), minlength=HELD) if kind == "boot" else np.isin(np.arange(HELD), rng.permutation(HELD)[:take])
    out = {}
    for a, x in arms.items():
        c = moments(w, x, z); l = np.concatenate([pcfast.skeletons(c[:1], HELD), pcfast.skeletons(c[1:], take)]); s = scores(l, truth)
        out[a] = {g: v.mean(-1) for g, v in s.items()}; out[a]["r2"] = 1 - ((x - m[held]) ** 2).mean(0) / m[held].var(0)
    return out

if __name__ == "__main__":
    kind, worlds, S, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); t = time.time()
    with Pool(4) as pool: got = pool.map(world_c, [(kind, s, S, K) for s in range(worlds)], chunksize=1)
    print(f"--- {kind}: {worlds} worlds, {S} studies, {K} resamples, {time.time() - t:.0f} s")
    for a in ("con|a", "ae|a", "true"):
        q = [f"{a}|{s}" for s in range(3)] if a != "true" else ["true"]
        g = lambda key, i: np.mean([w[x][key][i] for w in got for x in q])
        print(f"  {a:6s} score {g('brain-table', 0):.3f} (in resamples {np.mean([w[x]['brain-table'][1:].mean() for w in got for x in q]):.3f}) found {g('brain-table tp', 0):.2f} false {g('brain-table fp', 0):.2f} (in resamples {np.mean([w[x]['brain-table fp'][1:].mean() for w in got for x in q]):.2f})  R2", np.round(np.mean([w[x]['r2'] for w in got for x in q], 0), 2))
    for a, b in (("con|a", "con|b"), ("con|a", "ae|a")):
        A = np.array([[w[f"{a}|{s}"]["brain-table"] for s in range(3)] for w in got]); B = np.array([[w[f"{b}|{s}"]["brain-table"] for s in range(3)] for w in got])
        d = A.mean(1) - B.mean(1); sd = (1 if kind == "boot" else 2) * d[:, 1:].std(1); nine = (A[:, :, None, 0] - B[:, None, :, 0]).min((1, 2)) > 0
        print(f"  {a} - {b}: gap {d[:, 0].mean():+.3f}, SD over worlds {d[:, 0].std():.3f}, interval SD {sd.mean():.3f}, called better {np.mean((d[:, 0] >= .05) & (d[:, 0] - 1.96 * sd > 0) & nine):.2f}")
