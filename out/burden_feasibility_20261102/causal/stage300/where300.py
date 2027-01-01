"""Stage 300, post hoc (22 Dec, after the result; described, no rule): where in the brain does each factor change the scans?

Per voxel, least squares of the 2,000 training scans on the seven linked factors. A factor's own effect at a voxel is its
squared coefficient, less the estimate's own sampling variance, times the variance of the factor's own part (what the
other six do not explain linearly). Reported per GEO16 parcel: the share of the summed effect, and where the voxels lie
whose effect is at least 5% and 20% of the strongest voxel's. Linear only: a brain-wide effect (for example intensity
normalisation) shows as a flat share in every parcel.

From the stage root: PYTHONPATH=.:../regional_pilot_20261028/shim:../.. python causal/stage300/where300.py > causal/stage300/run/where.txt
"""

import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(D), str(D / "causal" / "stage300")]
import bank as BANK  # noqa: E402
import read300 as R3  # noqa: E402

ROOT = D / "bank_causal_nofield_fixedpos"
COLUMNS = list(BANK.CAUSAL_FACTORS)
NAMES = list(BANK.CAUSAL_FACTORS.values())


def main():
    assert COLUMNS == list(R3.K.COLUMNS)
    parcel = np.load(D / "causal/stage151/parcels.npz")["geometric"].ravel()
    z = np.load(ROOT / "train_zc.npy")[:, COLUMNS].astype(np.float64)
    z = (z - z.mean(0)) / z.std(0)
    n = len(z)
    x = np.column_stack([np.ones(n), z])
    inv = np.linalg.inv(x.T @ x)
    own = 1.0 / (np.diag(inv)[1:] * n)  # variance of each factor's part the other six do not explain
    for view in ("t1_04", "flair"):
        scans = np.load(ROOT / f"train_{view}.npy", mmap_mode="r").reshape(n, -1)
        assert scans.shape[1] == parcel.size
        xy, yy = np.zeros((8, parcel.size)), np.zeros(parcel.size)
        for i in range(0, n, 100):
            y = np.asarray(scans[i : i + 100], dtype=np.float64)
            xy += x[i : i + 100].T @ y
            yy += (y**2).sum(0)
        b = inv @ xy
        s2 = np.maximum(yy - (b * xy).sum(0), 0) / (n - 8)
        effect = (b[1:] ** 2 - np.diag(inv)[1:, None] * s2) * own[:, None]
        for f, e in zip(NAMES, effect):
            share = sorted(((e[parcel == k].sum() / e.sum(), k) for k in range(16)), reverse=True)[:4]
            print(f"{view:6s} {f:10s} share of the summed effect:  " + "  ".join(f"g{k:02d} {100 * s:.1f}%" for s, k in share))
            for cut in (0.05, 0.20):
                strong = e >= cut * e.max()
                where = sorted((((strong & (parcel == k)).sum() / strong.sum(), k) for k in range(16)), reverse=True)[:3]
                print(f"{'':17s} voxels at >= {100 * cut:.0f}% of the strongest: {strong.sum():6d}, in  "
                      + "  ".join(f"g{k:02d} {100 * s:.1f}%" for s, k in where))


if __name__ == "__main__":
    main()
