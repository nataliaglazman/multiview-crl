"""world499's codes: do they look like the known group numbers?"""
import sys
from cal2 import *
import world499 as W
import score486 as E, layers409 as L
def layer(s):
    g = np.random.default_rng([493, s]); return (g.standard_normal((292, 512)) * np.geomspace(1, .1, 292)[:, None] / 512 ** .5), g.standard_normal(292)
def joins(scanners, seeds=(42, 1)):
    code, shared, own, study = W.networks(scanners)
    got = {("P", s): list(code["P", s].astype(float)) for s in seeds} | {("U", 42): list(code["U", 42].astype(float))}
    for s in seeds:
        got["N", s] = E.answers([E.trainers(c.astype(np.float64), slice(0, N0)) for c in code["N", s]], *layer(s))
    return got, shared, own, study
if __name__ == "__main__":
    t0 = time.time(); got, *_ = joins("same"); x = blocks({k: v for k, v in got.items() if k[0] != "U"}); x["U"] = got["U", 42]; f = lambda l: " ".join(f"{v:.3f}" for v in l)
    a = {q: agree_272(x[q])[0] for q in ("N", "NN", "P", "U")}; np_ = agree_272(x["NP"], T)
    print(KNOWN + " U .605 | .646"); print("made-up  272: " + " ".join(f"{q} {v:.3f}" for q, v in a.items()) + f" NP {np_[0]:.3f} | NP trips {f(np_[1:])} || new: " + " ".join(f"{q} {agree_new([v[N0 + N1:] for v in x[q]]):.3f}" for q in x) + f"  {time.time() - t0:.0f} s", flush=True)
