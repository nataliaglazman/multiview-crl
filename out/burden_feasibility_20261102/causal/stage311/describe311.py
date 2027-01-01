"""Stage 311, described after the rules were read (22 Dec): aggregates only (score.json, maps.npz). Do T1 and FLAIR point
at the same places, and which tissue do the maps follow?"""
import json, sys
import numpy as np
out = sys.argv[1]
sc = json.load(open(out + "/score.json"))
mp = np.load(out + "/maps.npz", allow_pickle=False)
mask = mp["mask"].astype(bool)
pool = lambda v: v.reshape(96, 2, 96, 2, 96, 2).mean((1, 3, 5))
t1, fl = (pool(mp[f"average_{v}"].astype(np.float32))[mask] for v in ("T1", "FLAIR"))
q = np.quantile(t1, [0.25, 0.5, 0.75])
print("average T1 brightness inside the mask, quartiles", np.round(q, 2))
bins = np.digitize(t1, q)  # 0 darkest (fluid, deep grey edge) .. 3 brightest (white matter)
ijk = np.argwhere(mask)
x = -94.5 + 2 * ijk[:, 0]; y = -113.5 + 2 * ijk[:, 1]; z = -76.5 + 2 * ijk[:, 2]
names = [f"{a}_{v}_d{d}" for a in ("C1", "A1") for v in ("T1", "FLAIR") for d in (1, 2, 3)]
R = {(n, k): mp[f"{n}_{k}"].astype(np.float32)[mask] for n in names for k in ("brightness", "detail")}
print("\nshare of blocks with |r| >= .1, and mean r by tissue quartile of the average T1 (dark .. bright = white matter)")
for n in names:
    for k in ("brightness", "detail"):
        r = R[(n, k)]
        print(f"  {n:12s} {k:10s} {np.mean(np.abs(r) >= .1):.3f}   " + "  ".join(f"{r[bins == b].mean():+.3f}" for b in range(4))
              + f"   left/right white matter {r[(bins == 3) & (x < 0)].mean():+.3f}/{r[(bins == 3) & (x > 0)].mean():+.3f}")
print("\nspatial r between T1's and FLAIR's fine-detail maps (contrastive)")
for a in ("C1", "A1"):
    print(" ", a, np.round(np.corrcoef([R[(f"{a}_{v}_d{d}", 'detail')] for v in ("T1", "FLAIR") for d in (1, 2, 3)])[:3, 3:], 2).tolist())
print("contrastive against autoencoder, fine-detail maps, T1 then FLAIR")
for v in ("T1", "FLAIR"):
    print(" ", v, np.round(np.corrcoef([R[(f"{a}_{v}_d{d}", 'detail')] for a in ("C1", "A1") for d in (1, 2, 3)])[:3, 3:], 2).tolist())
wm = bins == 3
for v in ("T1", "FLAIR"):
    r = R[(f"C1_{v}_d1", "detail")]
    print(f"\nC1 {v} d1 fine detail in the white-matter quartile by height (MNI z): " + ", ".join(
        f"{lo}..{lo + 10}: {r[wm & (z >= lo) & (z < lo + 10)].mean():+.2f}" for lo in range(-50, 70, 10) if (wm & (z >= lo) & (z < lo + 10)).sum() > 200))
    print("   strongest blocks:", [(tuple(round(c) for c in m), round(r_, 2)) for _, m, r_ in sc["maps"][f"C1_{v}_d1"]["detail"]["peaks"]])
print("\nnames table: labels", len(sc["names"]["labels"]), "| score r among directions? columns", sc["names"]["columns"][:3], "...")
