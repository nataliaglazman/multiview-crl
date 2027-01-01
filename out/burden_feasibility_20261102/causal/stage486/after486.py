"""Stage 486, added AFTER part 1's results were read (31 Dec 2026), described only: where does the answers' better agreement come from?
seen = the 292 directions of the code that the answer layer uses, at the code's own size (nothing turned down). Answers = the same directions, sized by the answer layer.
  python after486.py O --adni A"""
import argparse
import json
from pathlib import Path

import numpy as np

import layers409 as L
import score481 as S
import score486 as M

q = argparse.ArgumentParser()
q.add_argument("o", type=Path)
q.add_argument("--adni", type=Path, required=True)
a = q.parse_args()
code, _, weight, bias = M.network(a.adni)
z = [M.trainers(c, slice(0, M.W.N)) for c in code]
u, s, vt = np.linalg.svd(weight)
seen = L.turned([x @ vt[: len(weight)].T for x in z])
np.savez(a.o / "local/set_seen.npz", t1=seen[0], flair=seen[1])
S.trip_one(a.o, "seen", 0)
x = {n: S.load(a.o, n, 0) for n in ("new", "seen", "said")}
out = {n: {k: float(v[k][0]) for k in ("agree", "agree 64", "read", "own", "faint")} for n, v in x.items()}
out["seen minus code, agreement"], out["answers minus seen, agreement"] = S.ends(x["seen"]["agree"] - x["new"]["agree"]), S.ends(x["said"]["agree"] - x["seen"]["agree"])
out["answers minus seen, reading"] = S.ends(x["said"]["read"] - x["seen"]["read"])
f = [w[: M.W.N] for w in M.answers(z, weight, bias)]
out["spread of the 1st, 50th, 100th, 200th, 292nd answer"] = [[round(float(y[:, i].std()), 3) for i in (0, 49, 99, 199, 291)] for y in f]
(a.o / "after.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1), "\nAFTER DONE", flush=True)
