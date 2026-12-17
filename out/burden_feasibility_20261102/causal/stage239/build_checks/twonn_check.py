import sys
import numpy as np
D = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102"
sys.path[:0] = [D + "/causal/stage107", D, "/home/ng24/projects/multiview-crl"]
import width_estimators as WE  # noqa: E402
from simworld import world  # noqa: E402
for k, scale, noise in ((4, 2.0, 0.3), (4, 4.0, 0.5), (8, 4.0, 0.5), (16, 1.0, 0.5), (8, 2.0, 0.3), (16, 2.0, 0.3)):
    tr, ho = world(k, scale, noise, 0)
    x = np.concatenate([tr, ho], axis=1)
    fit, read = WE.standardize(x[:, :1121], x[:, 1121:])
    both = np.concatenate([fit, read], axis=1)
    m, e = (both[0] + both[1]) / 2, (both[0] - both[1]) / 2
    ratio = float(np.trace(np.cov(e.T)) / np.trace(np.cov(m.T)))
    print(f"k {k:2d} (curvature {scale}, noise {noise}): TwoNN on the views' mean {WE.twonn(m):.2f}; noise ratio {ratio:.3f}", flush=True)
