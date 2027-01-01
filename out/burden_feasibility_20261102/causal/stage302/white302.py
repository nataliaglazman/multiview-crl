"""Stage 302: the white-matter map of every subject of the main bank (train 2000, val 400, test 1000), from the
generator itself; no scan is written. Run: python white302.py SPLIT N site/white_SPLIT.npz"""
import sys, time, warnings
from pathlib import Path
import numpy as np, torch
D = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102")
sys.path[:0] = [str(D), str(D.parents[1]), str(D / "causal/stage278")]
import effect as E  # noqa
torch.set_num_threads(1)
split, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ds, _ = E.dataset(split, n, {}, None)
    r = ds._inner.renderer; kept = {}; real = r.render_structure
    def structure(*a, **k):
        tissue, load = real(*a, **k); kept["t"] = tissue; return tissue, load
    r.render_structure = structure
    W = np.zeros((n, 64, 64, 64), bool); Z = np.zeros((n, 9), np.float32)
    for i in range(n):
        item = ds[i]; W[i] = kept["t"].cpu().numpy() == 2
        Z[i] = np.asarray(item["gt_latents"]["z_content"], dtype=np.float32)[:9]
np.savez_compressed(out, white=W, z=Z)
zc = np.load(D / f"bank_causal_nofield_fixedpos/{split}_zc.npy")
print(split, n, "latents equal the main bank's:", bool(np.abs(zc - Z).max() == 0))
