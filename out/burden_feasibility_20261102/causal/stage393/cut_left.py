"""Made-up scans only: stage 330's cut for all regions, then only g09 kept.  python cut_left.py WORK"""
import sys
from pathlib import Path
sys.path.insert(0, "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage330")
import window330 as W
w = Path(sys.argv[1]); W.MAPS = {16: W.MAPS[16]}
for s in ("train", "val", "test"):
    for v in ("t1", "flair"): W.cut(w / "boxes330", w / "bank_n4_192", s, v)
for f in (w / "boxes330").glob("*.npy"):
    if "_g09_" not in f.name: f.unlink()
