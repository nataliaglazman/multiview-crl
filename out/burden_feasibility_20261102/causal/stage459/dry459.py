"""Random numbers in the pack's file format: 300 people, every tenth place of an egg-shaped brain.   python dry459.py FOLDER"""
import sys
import numpy as np
p, r, n = sys.argv[1], np.random.default_rng(1), 300
g = np.stack(np.meshgrid(*(np.arange(-90, 91, 3.),) * 3, indexing="ij"), -1).reshape(-1, 3); mm = g[((g / [85, 65, 68]) ** 2).sum(1) < 1][::10].astype(np.float32)
for f in ("T1", "FL"): np.save(f"{p}/{f}.npy", r.normal(size=(n, len(mm))).astype(np.float32))
np.save(f"{p}/mm.npy", mm); age, sex, head = r.normal(75, 7, n), r.integers(0, 2, n).astype(float), r.normal(14, .1, n); a = (age - age.mean()) / age.std()
m = r.normal(size=(n, 7)); m[:, 4] = r.integers(0, 3, n); m[r.random((n, 7)) < .05] = np.nan; q = r.normal(size=(n, 197)); q[r.permutation(n)[:40]] = np.nan
names = np.array(["NfL", "p-tau217", "Abeta42/40", "cognition", "APOE4 count", "amyloid PET", "tau PET"])
np.savez(f"{p}/meta.npz", scanner=np.array([f"g{i:03d}" for i in r.integers(0, 40, n)]), cov=np.c_[age, a**2, sex, head], cov_names=np.array(["a", "b", "c", "d"]), markers=m, marker_names=names, main=names[:4], extra=np.c_[age, sex, head, r.normal(16, 2, n), r.normal(27, 4, n)], extra_names=np.array(["age", "sex", "log head size", "education", "BMI"]), measures=q, group=np.array(["train"] * 200 + ["other"] * 100))
print("dry pack", n, len(mm))
