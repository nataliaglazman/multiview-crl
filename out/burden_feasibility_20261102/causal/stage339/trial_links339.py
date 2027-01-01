"""Stage 339, the picture: links339.py on world331's made-up people.   python trial_links339.py FOLDER"""
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import adni_anchors as A
import bias304 as F
import graph331 as G
import links339 as L
import one339 as O
import score281 as S
import world331 as W

root = Path(sys.argv[1])
adni = W.make(root)
F.K = 8
G.STUDIES, G.SUBSETS, G.PICKS, G.PICK_STUDIES = 40, 10, 2, 4
rest = {k: "" for k in ("bank2", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs")}
code = S.code_paths(adni)[0]
where = {"F16": [adni / f"stage305/joined/{W.SC.ER}_s{s}.npz" for s in S.SEEDS], "R1": [code[f"Rstop_s{s}"] for s in S.SEEDS], "P1t": [code[f"ae512_s{s}"] for s in S.SEEDS]}
O.load = lambda _adni, kind: A.representations({f"{kind}_{i}": str(f) for i, f in enumerate(where[kind])}, {}, [], None)
saved, links, original = root / "saved", root / "links", G.load
saved.mkdir(), links.mkdir()
with W.tables():
    for kind in L.KINDS:
        G.load = original
        O.graph_cmd(Namespace(out=str(saved / f"graph_{kind}_both_0of1.npz"), kind=kind, how="both", chunk="0/1", adni=str(adni), measures="", **rest))
        G.load = original
        L.part(Namespace(out=str(links / f"{kind}.npz"), kind=kind, adni=str(adni), **rest))
L.join(Namespace(out=str(root / "links.npz"), parts=str(links), saved=str(saved)))
with np.load(saved / "graph_R1_both_0of1.npz") as d:
    d = {k: d[k] for k in d.files}
d["study"] = d["study"].copy()
d["study"][0, 0] += 0.1
np.savez(saved / "graph_R1_both_0of1.npz", **d)
try:
    L.join(Namespace(out=str(root / "bad.npz"), parts=str(links), saved=str(saved)))
except AssertionError as e:
    print("a changed score is refused:", e)
else:
    raise SystemExit("a changed score was not refused")
print("TRIAL DONE")
