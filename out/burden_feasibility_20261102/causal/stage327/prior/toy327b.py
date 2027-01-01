"""Stage 327, before its rules: toy327.py's test in a world closer to the scans. Three things differ:
  strength    what changes is strong in the image (brain, ventricles), what lasts runs from strong to faint (regional areas)
  relatives   what changes is correlated .6 with what lasts, so a readout can lean on lasting relatives between people, but
              not for a person's own change
  level       more features than the code can hold and a noisier image, so readings are nearer ADNI's

  python toy327b.py CASE R WORLDS JOBS OUT.npz      CASE as in toy327.py
"""
import sys, time
import numpy as np, torch
import toy327 as B
B.T, B.ST = 48, 6
RELATED, AMP_LAST, AMP_CHANGE, IMAGE = .6, (1.1, .15), (1.1, .7), .45
def world(seed, r, session=.3):
    T, ST, SE, N = B.T, B.ST, B.SE, B.N; g = np.random.default_rng([327, 2, seed]); n = sum(N.values()); at, k = {}, 0
    for name, m in N.items(): at[name] = np.arange(k, k + m); k += m
    rr = np.full(n, r); rr[at["near"]] = 1 - .35 * (1 - r); own = (1 - rr) / (1 - RELATED**2)  # the own part carries the whole change
    trait = g.standard_normal((n, T)); mix = g.standard_normal((T, ST)); mix /= np.linalg.norm(mix, axis=0); base = trait @ mix
    a = g.standard_normal((n, ST)); b = (1 - own)[:, None] * a + np.sqrt(1 - (1 - own)**2)[:, None] * g.standard_normal((n, ST))
    s1, s2 = (RELATED * base + np.sqrt(1 - RELATED**2) * q for q in (a, b)); t2 = .995 * trait + np.sqrt(1 - .995**2) * g.standard_normal((n, T))
    amp = np.r_[np.geomspace(*AMP_LAST, T), np.linspace(*AMP_CHANGE, ST), np.full(SE, session)]
    Z = [np.c_[trait, s1, g.standard_normal((n, SE))] * amp, np.c_[t2, s2, g.standard_normal((n, SE))] * amp]; D = amp.size + 10; X = {}
    for view in range(2):
        A = g.standard_normal((D, 200)) / np.sqrt(D); M = g.standard_normal((200, 160)) / np.sqrt(200)
        for v in range(2): X[view, v] = (np.tanh(1.5 * np.c_[Z[v], .7 * g.standard_normal((n, 10))] @ A) @ M + IMAGE * g.standard_normal((n, 160))).astype(np.float32)
    sd = np.concatenate([X[0, 0], X[0, 1]]).std(); u = np.sqrt((1 - r) * 2 * .25 / 2)
    y1, y2 = s1 + u * g.standard_normal(s1.shape), s2 + u * g.standard_normal(s1.shape)
    return torch.stack([torch.stack([torch.from_numpy(X[m, v] / sd) for v in range(2)]) for m in range(2)]), np.c_[y1, trait], y2 - y1, at
B.world = world
def one(seed, case, r):  # a joblib worker imports this file, so the world above is in place there too
    return B.one(seed, case, r)
if __name__ == "__main__":
    from joblib import Parallel, delayed
    case, r, worlds, jobs, path = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; t0 = time.time()
    R = [one(s, case, r) for s in range(worlds)] if jobs == 1 else Parallel(n_jobs=jobs)(delayed(one)(s, case, r) for s in range(worlds))
    np.savez_compressed(path, reads=np.stack([a for a, _ in R]).astype(np.float32), stops=np.stack([b for _, b in R]))
    print(f"b: {case} r {r}: {worlds} worlds, {time.time() - t0:.0f} s", flush=True)
