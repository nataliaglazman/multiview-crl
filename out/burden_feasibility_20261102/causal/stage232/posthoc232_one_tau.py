"""Stage 232, post hoc (16 Dec, after the results; not a rule; the user asked "but what if we only use pTau217 or tau
PET and not the other one?"): the graph with only one tau marker (pTau217 alone, or the merged tau PET alone), with
cognition left out (the user's sink assumption) and with the composite cognition node in. Exact, full sample, from
score.json's correlation matrices; aggregates only.

    python posthoc232_one_tau.py > run/posthoc232_one_tau.txt
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "stage226", HERE.parent / "stage225"):
    sys.path.insert(0, str(d))
import audit232_exact as AU  # noqa: E402
import posthoc232_merged as M  # noqa: E402
import score232 as S  # noqa: E402

rep = json.loads((HERE / "run" / "score.json").read_text())
names, n, scores = rep["corr"]["names"], rep["subjects"], rep["scores"]
t0 = list(S.TIER0)


def test(R, nm, x, y, cond):
    idx = [nm.index(x), nm.index(y)] + [nm.index(c) for c in cond]
    P = np.linalg.inv(R[np.ix_(idx, idx)])
    r = -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])
    z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(n - len(cond) - 3)
    return r, math.erfc(abs(z) / math.sqrt(2))


for drop, keep_tau in (("tau_pet", "ptau217"), ("ptau217", "tau_pet")):
    for with_cog in (False, True):
        print(f"== only {keep_tau} ({drop} left out); cognition {'in' if with_cog else 'left out'}")
        for s in ("42", "1", "2"):
            R, nm = M.merged(np.array(rep["corr"]["by_seed"][s]), names, scores)
            keep = [k for k, c in enumerate(nm) if c not in scores and c != drop and (with_cog or c != S.COG)]
            Rk, nk = R[np.ix_(keep, keep)], [nm[k] for k in keep]
            _, edges, cg = S.run_pc_t(AU.exact_data(Rk, n), nk)
            bio = [c for c in ("ptau217", "ab42_40", "nfl", "gfap", "tau_pet") if c in nk]
            bb = [e for e in edges if (e[0] in bio and S.S226.is_box(e[2])) or (e[2] in bio and S.S226.is_box(e[0]))]
            bc = [e for e in edges if S.COG in (e[0], e[2])]
            r, p = test(Rk, nk, keep_tau, "box224", t0 + [c for c in bio if c != keep_tau])
            raw = cg.sepset[nk.index(keep_tau), nk.index("box224")]
            sets = [sorted(nk[q] for q in t) for t in raw] if raw is not None else "adjacent"
            print(f"  seed {s}: biomarker-box edges {bb or 'none'}" + (f"; cognition's edges {bc}" if with_cog else "")
                  + f"\n    {keep_tau} - box224 given tier 0 + the other biomarkers r {r:+.3f} (p {p:.4f}); PC's stored "
                  f"sets {sets}")
