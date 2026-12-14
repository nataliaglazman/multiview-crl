"""K' (ridge first) with the kernel stage's penalty grid as run (.01, .1, 1) and widened (.01 ... 1000), at the real
n (710 / 272). Target depends on 3 units (true R2 .20) or none; the other units are noise."""
import runpy
import sys

import numpy as np

sim = runpy.run_path(sys.argv[1], run_name="sim_lib")  # defines KPrime, target, r2 (its main loop is guarded below)
KPrime, target, r2 = sim["KPrime"], sim["target"], sim["r2"]
grids = {"as run (.01-1)": (0.01, 0.1, 1.0), "widened (.01-1000)": (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)}
n_tr, n_he, reps = 710, 272, 3
for kind in ("null", "linear"):
    for gname, grid in grids.items():
        row = []
        for p in (20, 64, 512):
            vals = []
            for r in range(reps):
                rng = np.random.default_rng(1000 * r + p)
                z = rng.standard_normal((n_tr + n_he, p))
                y = target(z, kind, rng)
                m = KPrime(z[:n_tr], z[n_tr:], alphas=grid)
                vals.append(r2(y[n_tr:], m.predict(y[:n_tr, None])[0][:, 0]))
            row.append(f"p={p:>3} {np.mean(vals):+.3f}")
        print(f"{kind:>7} K' kernel penalty {gname:>19} | " + " | ".join(row))
