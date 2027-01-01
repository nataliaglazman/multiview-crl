"""Stage 489, added AFTER the answer was read (no words, group numbers only): the version one would draw graphs from (LD + NP) against the usual network, where the lost links sit, and what makes the interval of question 1 wide.
  python extra489.py   -> extra.json in the private folder"""
import json

import numpy as np

import answer489 as A

n, out = A.Numbers(), {}
full = lambda x: [float(v) for v in n.graph_ends(x)] + [x[:, 0].tolist()]
for a, b in (("qx", "c"), ("qx", "cx1"), ("qxa", "c"), ("qxb", "c")):
    out[f"F1 {a} - {b}"] = {h: full(n.get(a, "score", h) - n.get(b, "score", h)) for h in ("side", "one")}
for name, a, b in (("links found, with the trip", "qx1", "qx"), ("links found, both steps", "qx1", "q"), ("links found, two trips", "qx2", "qx")):
    out[name] = {m: full(n.get(a, "found")[..., j] - n.get(b, "found")[..., j]) for j, m in enumerate(A.NODES)}
ends = lambda x: [float(v) for v in n.ends(x)] + [x[:, 0].tolist()]
out["mean R2 of the seven"] = {v: {w: ends(n.get(v, w).mean(-1)) for w in ("whole", "own")} for v in A.F1.VERSIONS}
x = n.get("qx1", "score") - n.get("c", "score")
out["question 1, spread"] = {"people": float(2 * x[:, 1:].mean(0).std()), "copies": float((x[:, 0].var(ddof=1) / 3) ** .5)}
y = np.stack([n.get(v, "score")[:, 0] for v in ("qx", "qxa", "qxb", "qx1", "qx2")])
out["F1 by trips, each copy (0, 1/4, 1/2, 1, 2)"] = y.T.round(4).tolist()
(A.O / "extra.json").write_text(json.dumps(out, indent=1))
g = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({', '.join(f'{q:+.3f}' for q in v[3])})"
for k, v in out.items():
    if k.startswith("F1 q"):
        print(k, "| both scans", g(v["side"]), "| one scan", g(v["one"]))
    elif k.startswith("links"):
        print(k); [print("   ", m, g(q)) for m, q in v.items()]
    elif k.startswith("mean"):
        [print("   ", A.LABEL[m], {w: round(q[0], 3) for w, q in s.items()}) for m, s in v.items()]
    else:
        print(k, v)
