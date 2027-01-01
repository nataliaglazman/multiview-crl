"""Stage 494, added after the answer was read: the plain comparisons behind the cut, with intervals. Described only, no words.   python extra494.py -> extra.json"""
import json

import numpy as np

import swap494 as S

O, A9 = S.O, S.A9
f = lambda a, b: np.stack([np.load(O / f"graph/{a}_{b}_{s}.npz")["score"] for s in S.SEEDS])
full = lambda x: [float(v) for v in A9.ends(x)] + [x[:, 0].tolist()]
ASK = {
    "aligned twice, region detail put back: gain over aligned twice": (("x2", "x0"), ("x2", "x2")),
    "aligned twice, region detail put back: still missing": (("x0", "x0"), ("x2", "x0")),
    "aligned twice, general pattern put back: gain over aligned twice": (("x0", "x2"), ("x2", "x2")),
    "aligned twice, general pattern put back: still missing": (("x0", "x0"), ("x0", "x2")),
    "usual network with the new network's region detail: gain": (("c", "n"), ("c", "c")),
    "usual network with the new network's region detail: against the new network": (("c", "n"), ("n", "n")),
    "usual network with the new network's general pattern: gain": (("n", "c"), ("c", "c")),
    "usual network with the new network's general pattern: against the new network": (("n", "c"), ("n", "n")),
    "region detail put back against general pattern put back": (("x2", "x0"), ("x0", "x2")),
    "the new network's region detail against its general pattern, in the usual network": (("c", "n"), ("n", "c")),
}
out = {k: full(f(*a) - f(*b)) for k, (a, b) in ASK.items()}
hits = lambda a, b, k: float(np.mean([np.load(O / f"graph/{a}_{b}_{s}.npz")[k][0] for s in S.SEEDS]))
out["true links found of 2, false links"] = {f"{a} + {b}": [round(hits(a, b, "hits"), 3), round(hits(a, b, "false"), 3)] for a, b in [w for p in S.PAIRS for w in S.ways(p)] + [("x0", "none"), ("n", "none")]}
(O / "extra.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"{k}: {A9.g(v)}" if isinstance(v, list) else f"{k}: {v}")
