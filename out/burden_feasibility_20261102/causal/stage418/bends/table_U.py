"""Part U's full table from U_runs (no new run)."""
import json
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent
r2 = {k: v["R2"] for k, v in json.loads((S / "U_result.json").read_text())["rows"].items()}
a = {f.stem: np.load(f) for f in sorted((S / "U_runs").glob("*.npy"))}
pick = np.random.default_rng(302).integers(200, size=(10000, 200))
raw = a["nothing_-"][:, 2].mean()
out = ["network | scan | total bias | total without the spot as a cause | missing-spot bias [95%] | share left, spot-only | R2 of the spot"]
order = ("nothing_-", "true_eight_-", "true_seven_-", *(f"{n}_{s}_{v}" for n in ("none", "detail", "random", "alike") for s in (6, 7, 8) for v in ("T1", "FLAIR")), "loudest_512_T1", "loudest_512_FLAIR")
for k in order:
    if k not in a: continue
    x = a[k]; d = x[:, 0] - x[:, 1]; lo, hi = np.percentile(d[pick].mean(1), (2.5, 97.5)); n, v = k.rsplit("_", 1)
    out.append(f"{n.replace('_', ' ')} | {v} | {x[:, 0].mean():+.3f} | {x[:, 1].mean():+.3f} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {x[:, 2].mean() / raw:.2f} | " + (f"{r2[n.replace('_', ' ') + '|' + v]:.2f}" if v != "-" else "-"))
(S / "U_table.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))
