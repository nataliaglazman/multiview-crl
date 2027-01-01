"""Stage 302, before the rules (run from the repository root): how much treatment-effect bias does omitting the spot cause when the spot is partly its parent's?
True factors only (no code, no training): stage 298's task and estimator, the spot's value replaced by
a * brain + sqrt(1 - a^2) * (its own noise). 'seven' omits the spot, 'eight' has it."""
import sys
from multiprocessing import Pool
import numpy as np
from sklearn.model_selection import KFold
D = "out/burden_feasibility_20261102"
sys.path[:0] = [".", f"{D}/causal/stage298"]
import score298 as S8
zc = np.load(f"{D}/bank_causal_nofield_fixedpos_s283l/test_zc.npy").astype(float)[:, S8.COLS]
folds = list(KFold(5, shuffle=True, random_state=0).split(zc))
J = S8.J
def one(job):
    a, seed = job
    z = zc.copy(); z[:, J] = a * zc[:, 0] + np.sqrt(1 - a * a) * zc[:, J]
    out = {}
    for key, (w, t, y) in S8.paired_task(z, seed, folds).items():
        for arm, x in (("seven", np.c_[w, np.delete(z, J, axis=1)]), ("eight", np.c_[w, z])):
            out[key, arm] = S8.fit(t, y, x, folds, x.shape[1])[0]
    return a, seed, out
if __name__ == "__main__":
    links, seeds = (0.0, 0.6, 0.8), range(40)
    with Pool(4) as pool:
        rows = pool.map(one, [(a, s) for a in links for s in seeds])
    for a in links:
        r = [o for b, _, o in rows if b == a]
        for key in ("on", "off"):
            d = np.array([o[key, "seven"] - o[key, "eight"] for o in r]); e = np.array([o[key, "eight"] for o in r])
            print("link %.1f, spot %s: bias without the spot minus with it %+.4f (se %.4f over %d tasks); bias with all eight %+.4f" % (a, key, d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d), e.mean()))
