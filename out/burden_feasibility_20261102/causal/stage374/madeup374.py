"""Which rule for bends? Made-up codes only: the true factors of 1,000 training people of the main bank, rotated, with noise. No saved code is opened.
python madeup374.py N OUT.json KEY"""
import json, sys, time
from pathlib import Path
import numpy as np
import patch374 as P
from fast374 import read
BANK = P.ROOT / "bank_causal_nofield_fixedpos"; NAMES = ("brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal")
def r2(y, p): return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
def factors(split):
    import causal_bundle, bank as B
    c = list(B.CAUSAL_FACTORS); zc = np.load(BANK / f"{split}_zc.npy").astype(np.float64); return zc[:, c], causal_bundle.own_noise(zc, str(BANK), c)
def main(n, out, K):
    t0 = time.time(); order = np.random.default_rng(3740).permutation(2000); fit, use = np.sort(order[:1000]), np.sort(order[1000 : 1000 + n]); Z, OWN = factors("train"); Y = {}
    for v in ("t1_04", "flair"):
        x = np.load(BANK / f"train_{v}.npy", mmap_mode="r"); kept = P.brain(x); Y[v] = P.summarise(x[use], kept, P.patterns(x[fit], kept)).astype(np.float64)
    z = Z[use]; z = (z - z.mean(0)) / z.std(0); own = OWN[use]; k = z.shape[1]; flat = np.hstack([Y[v].reshape(n, -1) for v in Y]); cut = Y["t1_04"][0].size; w = P.weights(n)
    pred = np.column_stack([read(np.delete(z, f, 1), z[:, [f]])[:, 0] for f in range(k)]); print("each factor from the others, R2", np.round(r2(z, pred), 2), flush=True)
    def code(base, key, sd):
        q = np.random.default_rng([374, K, *key]); return base @ np.linalg.qr(q.standard_normal((k, k)))[0] + sd * q.standard_normal((n, k))
    lo, hi = .05, 1.0
    for _ in range(12):
        sd = (lo + hi) / 2; m = np.mean([r2(z, read(code(z, (0, i), sd), z)).mean() for i in range(3)]); lo, hi = (sd, hi) if m > .9 else (lo, sd)
    print("noise %.3f, factors read at %.3f" % (sd, m), flush=True)
    def sc(c):
        p = read(c, flat); return {v: P.scores(Y[v], (p[:, :cut] if v == "t1_04" else p[:, cut:]).reshape(Y[v].shape), w) for v in Y}
    straight = [code(z, (0, i), sd) for i in range(10)]; S = [sc(c) for c in straight]; bent, g = [], []
    for i, c in enumerate(straight):
        a = P.bend_to(c, [374, K, 9, i]); g.append(a); bent.append(sc(P.bend(c, a[0], [374, K, 9, i])[0]))
    refs = []  # three more flows of every straight code: what a bend takes, for d3
    for i, c in enumerate(straight):
        r = [sc(P.bend(c, P.bend_to(c, [374, K, 20 + j, i])[0], [374, K, 20 + j, i])[0]) for j in range(3)]; refs.append({v: np.array([q[v] for q in r]) for v in Y})
    print("bends: strength, recovery", [(round(a, 2), round(b, 3)) for a, b in g], "%.0f s" % (time.time() - t0), flush=True)
    see = {}  # the most of any cube that the factor adds to the other six (true values)
    whole = sc(z)
    for f in range(k):
        o = sc(np.delete(z, f, 1)); see[f] = {v: (whole[v][0] - o[v][0]) for v in Y}
    rng = np.random.default_rng(1); trio = lambda m: rng.choice(m, 3, replace=False); res = {}
    forms = ("off", "d1", "d2", "d3", "d3w")
    def draws(pairs):
        return {fm: {v: [P.judge([S[a][v] if a >= 0 else bent[~a][v] for a in x], [b[v] for b in y], fm, bent=[refs[a][v] for a in x] if fm[:2] == 'd3' else None) for x, y in pairs if fm[:2] != 'd3' or min(x) >= 0] for v in Y} for fm in forms}
    split = [(lambda q: (q[:3], q[3:]))(rng.permutation(10)[:6]) for _ in range(100)]
    for name, pairs in (("same", [(list(a), [S[i] for i in b]) for a, b in split]), ("bent", [(list(a), [bent[i] for i in b]) for a, b in split]), ("bent, reversed", [([~i for i in a], [S[i] for i in b]) for a, b in split])):
        d = draws(pairs); res[name] = {fm: {v: float(np.mean([c.any() for c, _ in d[fm][v]] or [np.nan])) for v in Y} for fm in forms}; print(name, res[name], flush=True)
    for how, keep in (("lost", 0.0), ("half lost", 0.5)):
        for f in range(k):
            y = z.copy(); y[:, f] = pred[:, f] + keep * (z[:, f] - pred[:, f]); L = [sc(code(y, (1, f, int(keep * 2), i), sd)) for i in range(4)]
            d = draws([(list(trio(10)), [L[i] for i in trio(4)]) for _ in range(40)]); e = {}
            for fm in forms:
                e[fm] = {v: [float(np.mean([c.any() for c, _ in d[fm][v]])), float(np.mean([see[f][v][np.where(c, x, -9).argmax()] >= .25 * see[f][v].max() for c, x in d[fm][v] if c.any()] or [np.nan]))] for v in Y}
            res[f"{how}: {NAMES[f]}"] = {"seen": {v: float(see[f][v].max()) for v in Y}, **e}; print(how, NAMES[f], json.dumps(res[f"{how}: {NAMES[f]}"]), "%.0f s" % (time.time() - t0), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))
    np.savez(Path(out).with_suffix(".npz"), straight=np.array([[s[v][0] for v in Y] for s in S]), bent=np.array([[s[v][0] for v in Y] for s in bent]), whole=np.array([whole[v][0] for v in Y]))
if __name__ == "__main__": main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
