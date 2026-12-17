"""Stage 232, post hoc (16 Dec, after the results; not a rule; the user asked "so there is really no connection between
the biomarkers and the codes?"): how much the 32 box nodes share with each biomarker beyond tier 0 (each box alone; all
32 together, F test and adjusted R2), and what separates the strongest biomarker-box pairs in the merged composite graph.
Exact, from score.json's correlation matrices; aggregates only.

    python posthoc232_boxes.py > run/posthoc232_boxes.txt
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "stage226", HERE.parent / "stage225"):
    sys.path.insert(0, str(d))
import audit232_exact as AU  # noqa: E402
import posthoc232_merged as M  # noqa: E402
import score232 as S  # noqa: E402

rep = json.loads((HERE / "run" / "score.json").read_text())
names, n, scores = rep["corr"]["names"], rep["subjects"], rep["scores"]
t0 = list(S.TIER0)


def r2(R, nm, y, xs):
    i = [nm.index(c) for c in xs]
    c = R[np.ix_(i, [nm.index(y)])][:, 0]
    return float(c @ np.linalg.solve(R[np.ix_(i, i)], c))


def test(R, nm, x, y, cond):
    idx = [nm.index(x), nm.index(y)] + [nm.index(c) for c in cond]
    P = np.linalg.inv(R[np.ix_(idx, idx)])
    r = -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])
    z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(n - len(cond) - 3)
    return r, math.erfc(abs(z) / math.sqrt(2))


for s in ("42", "1", "2"):
    R, nm = M.merged(np.array(rep["corr"]["by_seed"][s]), names, scores)
    boxes = [c for c in nm if S.S226.is_box(c)]
    print(f"== seed {s}")
    for y in ["ptau217", "ab42_40", "nfl", "gfap", M.TAU, S.COG]:
        base = r2(R, nm, y, t0)
        singles = []
        for b in boxes:
            gain = r2(R, nm, y, t0 + [b]) - base
            df = n - 3 - 2
            singles.append((gain / (1 - base), stats.f.sf(gain / (1 - base - gain) * df, 1, df), b))
        singles.sort(reverse=True)
        k = len(boxes)
        full = r2(R, nm, y, t0 + boxes)
        df2 = n - 3 - k - 1
        share = (full - base) / (1 - base)
        p = stats.f.sf(((full - base) / k) / ((1 - full) / df2), k, df2)
        print(f"  {y:10s} best box {singles[0][2]} partial R2 {singles[0][0]:.3f} (p {singles[0][1]:.1e}); boxes p<.01: "
              f"{sum(x[1] < .01 for x in singles)}/32 (Bonferroni {sum(x[1] < .01 / 32 for x in singles)}); all 32 "
              f"together: partial R2 {share:.3f}, adjusted {1 - (1 - share) * (n - 4) / df2:.3f}, F p {p:.1e}")
R, nm = M.merged(np.array(rep["corr"]["by_seed"]["42"]), names, scores)
sb = [k for k, c in enumerate(nm) if c not in scores]
Rb, nb = R[np.ix_(sb, sb)], [nm[k] for k in sb]
_, _, cg = S.run_pc_t(AU.exact_data(Rb, n), nb)
print("== seed 42, merged composite graph: what separates the strongest biomarker-box pairs")
for b, x in [(M.TAU, "box224"), ("ptau217", "box224"), ("gfap", "box224"), ("nfl", "box028")]:
    raw = cg.sepset[nb.index(b), nb.index(x)]
    r0, p0 = test(Rb, nb, b, x, t0)
    rc, pc = test(Rb, nb, b, x, t0 + [S.COG])
    print(f"  {b} - {x}: r given tier 0 {r0:+.3f} (p {p0:.1e}); given tier 0 + cognition {rc:+.3f} (p {pc:.3f}); "
          f"stored sets {[sorted(nb[q] for q in t) for t in raw] if raw is not None else None}")
print("== cognition as a sink: the box-biomarker pairs without cognition in the graph, and the collider algebra (seed 42)")
bio = ["ptau217", "ab42_40", "nfl", "gfap", M.TAU]
for s in ("42", "1", "2"):
    R, nm = M.merged(np.array(rep["corr"]["by_seed"][s]), names, scores)
    keep = [k for k, c in enumerate(nm) if c not in scores and c != S.COG]
    Rk, nk = R[np.ix_(keep, keep)], [nm[k] for k in keep]
    _, edges, cg = S.run_pc_t(AU.exact_data(Rk, n), nk)
    bb = [e for e in edges if (e[0] in bio and S.S226.is_box(e[2])) or (e[2] in bio and S.S226.is_box(e[0]))]
    print(f"  seed {s}: graph without cognition and scores, biomarker-box edges: {bb or 'none'}")
    for b, x in [(M.TAU, "box224"), ("ptau217", "box224"), ("gfap", "box224"), ("nfl", "box028")]:
        r1, p1 = test(Rk, nk, b, x, t0 + [c for c in bio if c != b])
        raw = cg.sepset[nk.index(b), nk.index(x)]
        print(f"    {b} - {x}: given tier 0 + the other biomarkers r {r1:+.3f} (p {p1:.3f}); PC's stored sets "
              f"{[sorted(nk[q] for q in t) for t in raw] if raw is not None else 'adjacent'}")
R, nm = M.merged(np.array(rep["corr"]["by_seed"]["42"]), names, scores)
sb = [k for k, c in enumerate(nm) if c not in scores]
Rb, nb = R[np.ix_(sb, sb)], [nm[k] for k in sb]
rbt, _ = test(Rb, nb, "box224", M.TAU, t0)
rbc, _ = test(Rb, nb, "box224", S.COG, t0)
rtc, _ = test(Rb, nb, M.TAU, S.COG, t0)
print(f"  given tier 0: box224-tau_pet {rbt:+.3f}, box224-cognition {rbc:+.3f}, tau_pet-cognition {rtc:+.3f}; "
      f"conditioning on cognition adds {-rbc * rtc / math.sqrt((1 - rbc ** 2) * (1 - rtc ** 2)):+.3f} to a pair with "
      f"opposite-signed effects; the partial given cognition is "
      f"{(rbt - rbc * rtc) / math.sqrt((1 - rbc ** 2) * (1 - rtc ** 2)):+.3f}")
