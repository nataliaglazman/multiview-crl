"""Gate G1: the new people are new and from the same population."""
import numpy as np
from scipy.spatial.distance import cdist
D = "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos"; c = [0, 1, 2, 5, 6, 7, 8]
z = {s: np.load(f"{D}/{s}_zc.npy").astype(float)[:, c] for s in ("train", "val", "test")}; n = np.load(f"{D}_s385new/test_zc.npy").astype(float)[:, c]; o = np.concatenate(list(z.values())); t = z["train"]
d, own = cdist(n, o).min(), cdist(n, n) + 9 * np.eye(len(n)); g = (n.mean(0) - t.mean(0)) / np.sqrt(n.var(0) / len(n) + t.var(0) / len(t)); r = n.std(0) / t.std(0)
v, w = np.load(f"{D}_s385new/test_vox.npy"), np.load(f"{D}/train_vox.npy"); rs = {k: (np.load(f"{D}_s385new/test_{k}_res.npy", mmap_mode="r")[:200].astype(float).std(), np.load(f"{D}/test_{k}_res.npy", mmap_mode="r")[:200].astype(float).std()) for k in ("t1_04", "flair")}
print(len(n), "new people; nearest main-bank person", round(d, 3), "; nearest new pair", round(own.min(), 3)); print("mean differences in standard errors", np.round(g, 2).tolist(), "; SD ratios", np.round(r, 3).tolist()); print("lesion voxels, mean", round(v.mean(), 1), "against", round(w.mean(), 1), "; residual SD new / old", {k: [round(float(x), 4) for x in y] for k, y in rs.items()})
print("G1", "passes" if len(n) == 1000 and d > 1e-3 and own.min() > 1e-3 and (abs(g) < 4).all() and (abs(r - 1) < .1).all() else "FAILS")
