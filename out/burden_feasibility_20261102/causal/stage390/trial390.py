"""The read and rule steps on made-up people, start to end (small). python trial390.py DIR"""
import sys, json, time, numpy as np, types
import join390 as J
D = sys.argv[1]; r = np.random.default_rng(3); T, N, p = 1121, 431, 64
g = r.standard_normal((T+N, 20)); g[T:] *= 1
def code(kind, s):
    q = np.random.default_rng([ord(kind[0]), s]); W = q.standard_normal((20, p))/20**.5; a, b = g@W, g@W
    if kind in ("P1t", "P1", "A512"): b = g@q.standard_normal((20, p))/20**.5
    x = np.stack([a, b]) + (.7 if kind in ("R1", "C512") else 1)*q.standard_normal((2, T+N, p))
    return ("code", p, None, x[:, :T], x[:, T:])
rows = np.concatenate([np.sort(r.choice(T, 710, False)), T+np.sort(r.choice(N, 272, False))])
y = g[rows][:, r.integers(0, 20, 84)] + 1.*r.standard_normal((982, 84))
reps = {f"{k}_{s}": code(k, int(s)) for k in J.KINDS for s in J.SEEDS}
J.load = lambda a: (reps, T, list(J.OLD), rows, y, 181)
J.BACKEND = "threading"; J.WIDTHS, J.PARTS = (.25,), (.3,)
json.dump({"passes": True, "largest distance": 0.}, open(D+"/gate.json", "w"))
t = time.time(); J.read(types.SimpleNamespace(gate=D+"/gate.json", path=D+"/read.npz", jobs=4)); print(time.time()-t)
J.rule(types.SimpleNamespace(path=D+"/gate.json", read=D+"/read.npz", out=D+"/rule.txt", json=D+"/result.json"))
