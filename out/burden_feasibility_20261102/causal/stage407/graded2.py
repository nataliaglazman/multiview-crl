"""Codes of the stored test people against the codes that were graded (emb_view1, emb_view2 of the saved bundles). Opens no factor. python graded2.py OUT"""
import sys, collections
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent; C = S.parent; worst = collections.Counter(); none = 0; off = []
for f in sorted((Path(sys.argv[1]) / "codes").glob("*.npz")):
    p = [q for q in (C / f.name, C / "pool" / f.name) if q.exists()]
    if not p: none += 1; continue
    with np.load(p[0], allow_pickle=True) as a: ref = np.stack([a["emb_view1"], a["emb_view2"]])
    z = np.load(f)["test"]
    off.append(9.0 if ref.shape != z.shape else float((np.sqrt(((z - ref) ** 2).mean(1)) / ref.std(1)).max()))
print(len(off), "compared, furthest", max(off, default=0), "of a spread; more than 1%:", sum(x > 0.01 for x in off), "; no saved bundle found:", none)
