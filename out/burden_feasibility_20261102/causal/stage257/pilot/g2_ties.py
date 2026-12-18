"""Made-up data only (18 Dec, after gate G2 stopped stage 257's fine and nets parts on ADNI).

Question: can W held to O's settings (core257.held_to_old) sit 1e-4 to 1e-3 from O (core235.reads_folds) with no fault
in either reader? Finding: yes. A measure that a 128-wide set does not read takes a setting whose kernel is the identity
on the fitting rows (gamma .3 or 1); all eight such settings have exactly the same training score. O takes the first in
its order (alpha .001), core254's read_chain the first in its own (alpha 1). Every prediction is then zero, except for a
held person with one near neighbour among the fitting rows: that prediction is exp(-gamma d) y / (1 + alpha), so the two
differ by about half of exp(-gamma d) y. Sizes below.

    python pilot/g2_ties.py > pilot/g2_ties.log
"""
import sys
from pathlib import Path

import numpy as np

sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_score257 as T  # noqa: E402  (sets the import path)

K, C = T.K, T.C
import crop_gate as G  # noqa: E402

A, GM = list(G.GRID["alpha"]), list(G.GRID["gamma"])
n = 1019
splits = K.outer_splits(n)
i, j = int(splits[0][1][0]), int(splits[0][0][0])  # i is held out in fold 0, j is fitted there
print("O's grid: alpha", A, "gamma", GM, "; 26 noise measures, n = 1019")
for width, gap in ((128, 25.0), (128, 50.0), (128, 57.0), (128, None), (64, 25.0), (64, None)):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((n, width))
    if gap:
        x[j] = x[i] + rng.standard_normal(width) * np.sqrt(gap / width)
    y = rng.standard_normal((n, 26))
    y = (y - y.mean(0)) / y.std(0)
    centred = [y[tr] - y[tr].mean(0) for tr, _ in splits]
    xs = G.standardized(x)
    d = float(((xs[i] - xs[j]) ** 2).sum())
    p, _ = K.reads_folds(x, centred, splits)
    h = C.read_chain(x, None, {}, centred, splits, gammas=tuple(GM), alphas=tuple(A), scalings=("even",))["B"]
    diff = np.abs(h["pred"] - p)
    r2 = 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    r2h = 1 - ((y - h["pred"]) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    tied = sum(h["picks"][f][c][2] != A[0] and h["picks"][f][c][1] >= 0.3 for f in range(5) for c in range(26))
    print(f"{width} columns, pair at squared distance {d:.0f} (typical {2 * width}): largest prediction difference "
          f"{diff.max():.1e}; people who differ by more than 1e-9: {int((diff.max(1) > 1e-9).sum())}; largest change of a "
          f"measure's R2 {np.abs(r2 - r2h).max():.1e}; fits where W held took an identity-kernel setting with alpha above "
          f"{A[0]}: {tied} of 130")
