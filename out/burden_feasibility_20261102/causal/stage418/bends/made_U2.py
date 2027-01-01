"""Part U2/U3's program on made-up numbers only: a pack with random codes."""
import json, time
import numpy as np
import study_U2 as U
rng = np.random.default_rng(0)
z = rng.standard_normal((1000, 8)); names = ["brain","ventricle","burden","spot","thickness","temporal","lr","sulcal"]
load = rng.standard_normal((8, 512)) * np.exp(-np.arange(512) / 60)
knows = z @ load + .3 * rng.standard_normal((1000, 512)) ; less = np.delete(z, 3, 1) @ np.delete(load, 3, 0) + .3 * rng.standard_normal((1000, 512))
d = {}
for n, x in (("alike 6", knows), ("none 6", less), ("contrastive128 6", knows[:, :128])):
    for t in ("T1", "FLAIR"): d[f"{n}|{t}"] = U.turned(x, x)[0]
np.savez("/tmp/claude-9972/-home-ng24-projects-multiview-crl/5a071e18-1284-5cc8-94d2-1ace203892ce/scratchpad/made.npz", z=z, own=z, adj=np.zeros((8, 8), int), names=np.array(names), r2="{}", wide="{}", **d)
p = U.load("/tmp/claude-9972/-home-ng24-projects-multiview-crl/5a071e18-1284-5cc8-94d2-1ace203892ce/scratchpad/made.npz")
# the turn of the axes must not change an estimate
import cost303 as B
from est418 import chosen
s = B.studies(z, 5, 3)["on"]; f = B.folds_for(1000)
print("turned against not:", chosen(s, np.c_[s["w"], U.block(less)], f, 3) - chosen(s, np.c_[s["w"], U.block(p["codes"]["none 6|T1"].astype(float))], f, 3), U.gentle(s, np.c_[s["w"], U.block(less)], f) - U.gentle(s, np.c_[s["w"], U.block(p["codes"]["none 6|T1"].astype(float))], f))
for n, v in U.rows_of({k: 0 for k in d if "T1" in k}):
    t0 = time.time(); g = np.array([U.one(p, n, v, t) for t in range(4)]); print(n, v, g.mean(0).round(3), "sec a study", round((time.time() - t0) / 4, 1), flush=True)
