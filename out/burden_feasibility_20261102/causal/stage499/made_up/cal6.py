from cal4 import *
for h in map(float, sys.argv[1:]):
    W.HEART = h; t0 = time.time(); got, *_ = joins("same"); x = blocks({k: v for k, v in got.items() if k[0] != "U"}); f = lambda l: " ".join(f"{v:.3f}" for v in l)
    n = N0; z = {q: [M.scaled(v[:n], np.arange(n)) for v in x[q]] for q in x}
    inside = {q: ratio([M.agreement(z[q], np.arange(0, 900), np.arange(900, n))]) for q in ("N", "P")}
    a = {q: agree_272(x[q])[0] for q in ("N", "NN", "P")}; np_ = agree_272(x["NP"], T)
    print(f"by heart {h}: training people themselves N {inside['N']:.3f} P {inside['P']:.3f}; 272: " + " ".join(f"{q} {v:.3f}" for q, v in a.items()) + f" NP {np_[0]:.3f} | NP trips {f(np_[1:])}  {time.time() - t0:.0f} s", flush=True)
