"""Stage 394, stop 2 measured exactly: the spot itself is the scan of stage 302's bank minus the same person's scan of the main bank (stage 302's gate B1: nothing else differs). How much of it do the projections leave?
Three numbers a scan type, new people: the share of the spot's size (root of squared voxels, person differences only) that is left; the same for its image on the own part (slopes); and how large the spot is beside everything else in the cube, in scans and leftovers."""
import json
import sys

import numpy as np

import build394 as B
import spot302 as S2

own = np.load(B.BANK / "test_zc.npy")[:, S2.DIM].astype(np.float64)
own = (own - own.mean()) / own.std()
cube = S2.box_mask(S2.CUBE).ravel()
norm = lambda x: float(np.sqrt((x**2).sum()))
for seed in map(int, sys.argv[1:]):
    out = {}
    for view in B.VIEWS:
        with np.load(B.STORE / f"bank_a{seed}/fit_{view}.npz") as f:
            at, mean, q = f["at"], f["mean"], f["patterns"]
        scan = B.flat("test", view, at)
        d = scan - np.load(B.D / f"bank_causal_nofield_fixedpos/test_{view}.npy", mmap_mode="r").reshape(1000, -1)[:, at]
        d, x, inside = d - d.mean(0), scan - scan.mean(0), cube[at]
        left, rest = d - (d @ q.T) @ q, x - (x @ q.T) @ q
        out[view] = {"spot left": norm(left) / norm(d), "its image on the own part left": norm(own @ left) / norm(own @ d), "spot beside all else in the cube, scans": norm(d[:, inside]) / norm((x - d)[:, inside]),
                     "leftovers": norm(left[:, inside]) / norm((rest - left)[:, inside])}
    (B.STORE / f"bank_a{seed}/spot_left.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"SPOT LEFT a{seed}: " + "; ".join(f"{v} " + ", ".join(f"{k} {n:.3f}" for k, n in o.items()) for v, o in out.items()), flush=True)
