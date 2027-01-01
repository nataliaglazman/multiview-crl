"""Stage 351's bank gate: the rebuilt bank H against stage 283's saved records. Prints one line per item; the last line
is BANK MATCHES only if every item is equal. Run from the repository root."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2]
OLD, NEW = D / "bank_causal_nofield_fixedpos_s283h", D / "bank_causal_nofield_fixedpos_s283h_s351"
ok = True


def item(name, equal, note=""):
    global ok
    ok &= bool(equal)
    print(f"{'equal' if equal else 'DIFFERS'}  {name}  {note}", flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


for name in [f"{s}_{k}.npy" for s in ("train", "val", "test") for k in ("zc", "vox", "cells")] + ["causal_adj.npy"]:
    item(name, sha(OLD / name) == sha(NEW / name), sha(NEW / name))
item("bank283.json (gain, and how the scans differ from the main bank's)",
     json.loads((OLD / "bank283.json").read_text()) == json.loads((NEW / "bank283.json").read_text()))
for key in ("t1_04", "flair"):
    a, b = np.load(OLD / f"basis_{key}.npz"), np.load(NEW / f"basis_{key}.npz")
    item(f"basis_{key} arrays' names", a.files == b.files, str(a.files))
    for k in a.files:
        same = np.array_equal(a[k], b[k])
        gap = "" if same or a[k].shape != b[k].shape else f"largest difference {np.abs(a[k].astype(float) - b[k]).max():.3g}"
        item(f"basis_{key} {k} {a[k].shape}", same, gap)
sizes = {"train": 2000, "val": 400, "test": 1000}
for split, n in sizes.items():
    for key in ("t1_04", "flair"):
        x = np.load(NEW / f"{split}_{key}.npy", mmap_mode="r")
        item(f"{split}_{key} shape", x.shape == (n, 64, 64, 64), str(x.shape))
print("BANK MATCHES" if ok else "BANK DOES NOT MATCH")
sys.exit(0 if ok else 1)
