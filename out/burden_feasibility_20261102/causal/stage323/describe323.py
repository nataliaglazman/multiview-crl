"""Stage 323, described beside the rules (looked at after the result; no verdict rests on it). Group results only.  python describe323.py PARTS"""
import sys

import numpy as np

import check323 as K
from check318 import LESION, ends, middle

WAYS = ("as now", "same settings", "a tenth", "a hundredth")
P = sys.argv[1]
G = {(c, n): K.load(P, f"best_both_{c}_{n}") for c in "ER" for n in (0, 32, 64, 128)}
names = sorted(G["E", 0])
show = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
price = np.array([G["E", 0][m][2][0] for m in names])
print(f"nothing adjusted: mean of {len(names)} measures {price.mean():.3f}")
for c, label in (("E", "regional"), ("R", "whole-brain")):
    b = np.array([[middle(G[c, 0][m][0][:, w])[0] for w in range(4)] for m in names])
    print(f"{label}: share of the bias removed " + ", ".join(f"{w} {1 - b[:, i].mean() / price.mean():.2f}" for i, w in enumerate(WAYS)))
    print(f"   lower than as now in: " + ", ".join(f"{w} {int((b[:, i] < b[:, 0]).sum())} of {len(names)}" for i, w in enumerate(WAYS) if i)
          + "; below zero (over-corrected) in: " + ", ".join(f"{w} {int((b[:, i] < 0).sum())}" for i, w in enumerate(WAYS)) + f"; lowest with a tenth {b[:, 2].min():+.3f}")
print("\nlesion load, both scans: bias, change from the same code as now with all its numbers")
for c, label in (("E", "regional"), ("R", "whole-brain")):
    now = G[c, 0][LESION][0][:, 0]
    for n in (0, 128, 64, 32):
        x = G[c, n][LESION]
        print(f"  {label:11s} {n or 'all':>3}: reads {1 - middle(x[1])[0]:.3f}; " + "; ".join(f"{WAYS[w]} {middle(x[0][:, w])[0]:.3f}, {show(ends(middle(x[0][:, w]) - middle(now)))}" for w in (0, 2)))
print("\nlesion load, both scans, regional minus whole-brain at the same number of components")
for n in (0, 128, 64, 32):
    for w in (0, 2):
        e, r = (G[c, n][LESION][0][:, w] for c in "ER")
        pairs = (e[:, None, 0] - r[None, :, 0]).ravel()
        print(f"  {n or 'all':>3} {WAYS[w]:8s} {show(ends(middle(e) - middle(r)))}, seed pairs {pairs.min():+.3f} to {pairs.max():+.3f}")
gain = {c: np.array([middle(G[c, 0][m][0][:, 2])[0] - middle(G[c, 0][m][0][:, 0])[0] for m in names]) for c in "ER"}
unread = np.array([middle(G["E", 0][m][1])[0] for m in names])
print(f"\nregional: gain from the gentler adjustment by measure: median {np.median(gain['E']):+.3f}, from {gain['E'].min():+.3f} to {gain['E'].max():+.3f}; "
      f"correlation with the unread share {np.corrcoef(gain['E'], unread)[0, 1]:+.2f}; larger than the whole-brain code's in {int((gain['E'] < gain['R']).sum())} of {len(names)}")
