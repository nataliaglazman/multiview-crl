"""After stage 354 (26 Dec 2026): "i thought that in general autoencoder cross seed stability isn't that high though?" Synthetic codes of stage 184: runs compared unit by unit
(best one-to-one match, mean |correlation|) and as whole codes. Chance for the unit match: the same code against a random rotation of itself. Described only."""
import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment

import seed_stability as S

r = np.random.default_rng(354)


def match(a, b):
    c = np.abs(np.corrcoef(a.T, b.T)[: a.shape[1], a.shape[1] :])
    i, j = linear_sum_assignment(-c)
    return c[i, j].mean()


for width in ("10", "16"):
    codes = S.load_synthetic(width, "..")[0]
    for side in "CA":
        mine = {k: np.stack([S.standardize(v, v)[0] for v in c]) for k, c in codes.items() if S.side_of(k) == side}
        real = [np.mean([match(mine[i][v], mine[j][v]) for v in (0, 1)]) for i, j in itertools.combinations(mine, 2)]
        turned = [np.mean([match(c[v], c[v] @ np.linalg.qr(r.standard_normal((c.shape[2],) * 2))[0]) for v in (0, 1)]) for c in mine.values() for _ in range(5)]
        print(width, "units", "contrastive" if side == "C" else "autoencoder", f"unit by unit {np.median(real):.3f} ({min(real):.3f} to {max(real):.3f}); same code randomly turned {np.median(turned):.3f}")
