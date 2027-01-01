"""Stage 491, added after the answer was read: where the gain and the loss sit, measure by measure. Described only, no words; group numbers from parts/.
  python extra491.py -> extra.json, extra.txt"""
import json

import numpy as np

import answer491 as A

A9, O = A.A9, A.O
n, out = A.Numbers(), {}
pairs = [("n", "c"), ("s", "c"), ("n", "q"), ("s", "q"), ("s", "n"), ("s", "f"), ("n", "f"), ("q", "c")]
full = lambda x: [float(v) for v in A9.ends(x)] + [x[:, 0].tolist()]
for a, b in pairs:
    d = n.get(a, "found") - n.get(b, "found")
    out[f"links found, {a} - {b}"] = {m: full(d[..., j]) for j, m in enumerate(A9.NODES)}
import look471  # noqa: E402,F401
import read420 as R  # noqa: E402

for a, b in pairs:
    d = n.get(a, "own") - n.get(b, "own")
    out[f"own part read, {a} - {b}"] = {m: [float(v) for v in R.over(d[..., j])] + [d[:, 0, j].tolist()] for j, m in enumerate(A9.NODES)}
one = {v: full(n.get(v, "score") - n.get(v, "score", "one")) for v in ("s", "n", "c", "e", "f")}
out["F1, both scans minus one"] = one
true = float(n.z["true", 0, "side"]["score"][0])
out["share of the way from the usual network to the measured values"] = {v: float((n.get(v, "score")[:, 0].mean() - n.get("c", "score")[:, 0].mean()) / (true - n.get("c", "score")[:, 0].mean())) for v in ("s", "n", "q", "f")}
x, y = (np.array([[n.get(v, w)[:, 0].mean(0)[j] for j in range(7)] for v in "sncqfe"]) for w in ("own", "found"))
out["over 6 networks: correlation of own part read with links found, a measure at a time"] = {m: float(np.corrcoef(x[:, j], y[:, j])[0, 1]) for j, m in enumerate(A9.NODES)}
(O / "extra.json").write_text(json.dumps(out, indent=1))
L = []
for k, v in out.items():
    L.append(k)
    for m, r in v.items():
        L.append(f"   {m}: " + (A9.g(r) if isinstance(r, list) else f"{r:+.2f}"))
(O / "extra.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
