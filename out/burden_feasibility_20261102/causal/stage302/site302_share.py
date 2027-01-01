"""Stage 302, after the reading: how much of rung A's spot lies in each of stage 151's 16 fixed parcels? The share of the
scans' squared change (rung A minus the main bank), 200 test subjects. Run: python site302_share.py (read-only, seconds)"""
import numpy as np
from pathlib import Path
D = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102")
P = np.load(D / "causal/stage151/parcels.npz")["geometric"]
main = D / "bank_causal_nofield_fixedpos"; rung = D / "bank_causal_nofield_fixedpos_s302a"
idx = np.arange(0, 1000, 5)
for view in ("t1_04", "flair"):
    a, b = (np.load(p / f"test_{view}.npy", mmap_mode="r") for p in (main, rung))
    share = []; lo, hi = np.array([99] * 3), np.zeros(3, int)
    for i in idx:
        d = np.square(np.asarray(b[i], float) - np.asarray(a[i], float)).reshape(P.shape) if a[i].size == P.size else None
        if d is None: raise SystemExit(f"shape {a[i].shape} against {P.shape}")
        w = np.argwhere(d > 0); lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
        share.append([d[P == p].sum() / d.sum() for p in range(16)] + [d[P < 0].sum() / d.sum()])
    share = np.array(share); m = share.mean(0)
    print(view, "changed voxels span", lo, hi, "| mean share of the squared change by parcel:", {f"g{p:02d}": round(float(m[p]), 3) for p in np.argsort(-m)[:5] if p < 16 and m[p] > 0}, "outside all parcels", round(float(m[16]), 3))
    for p in np.argsort(-m[:16])[:2]:
        s = share[:, p]; print(f"   g{p:02d}: smallest {s.min():.2f}, 10% {np.quantile(s, .1):.2f}, median {np.median(s):.2f}, 90% {np.quantile(s, .9):.2f}, largest {s.max():.2f}; a person's whole spot (>= .99) in {(s >= .99).mean():.0%}")
print("parcel sizes:", {f"g{p:02d}": int((P == p).sum()) for p in (1, 9)}, "values", np.unique(P)[:3])
