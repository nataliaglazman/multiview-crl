"""The one missing bias of attempt R (described only): 512 local-detail numbers of the whole brain at 1 mm (h512N), beside local detail by region (gN) and the three region codes.   python one_bias418.py O --adni A"""
import sys
from pathlib import Path

import numpy as np

import all371 as X
import levels_real418 as J
import read406 as V

O, A = Path(sys.argv[1]), Path(sys.argv[3])
fine = A / "stage418fine"
for b in ("h512N", "gN"):
    if not (O / f"local/gram_{b}.npz").exists():
        (O / f"local/gram_{b}.npz").symlink_to((fine / f"local/gram_{b}.npz").resolve())
    if not (O / f"bias/{b}_0_side.npz").exists():
        J.SETS[b] = [b]
        J.bias_one(O, b)
new, old = (dict(np.load(f)) for f in (O / "bias/gN_0_side.npz", fine / "bias/gN_0_side.npz"))
far = max(float(np.abs(new[k] - old[k]).max()) for k in ("bias", "usual", "price"))
if far > 5e-4:
    raise SystemExit(f"A CHECK FAILS: gN's bias comes out {far:.1e} away")
w, f3 = X.weights(X.COUNTS), lambda v: f"{v[0]:.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
runs = {"h512N": [O / "bias/h512N_0_side.npz"], "gN": [O / "bias/gN_0_side.npz"], "region codes": [A / f"stage384/bias/Rc_{i}_side.npz" for i in range(3)], "1 mm whole-brain codes": [fine / f"bias/x{s}_0_side.npz" for s in (42, 1, 2)]}
lines = [f"check, gN again: largest gap {far:.1e}"]
for how, key in (("usual", "usual"), ("gentler", "bias")):
    d = {k: J.drawn(np.stack([np.load(f)[key] @ w for f in fs])) for k, fs in runs.items()}
    lines += [f"{how}: {k} {f3(V.ends(x))}" for k, x in d.items()] + [f"{how}: h512N leaves less than {k} by {f3(V.ends(d[k] - d['h512N']))}" for k in d if k != "h512N"] + [f"{how}: gN leaves less than region codes by {f3(V.ends(d['region codes'] - d['gN']))}"]
(O / "one_bias.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
