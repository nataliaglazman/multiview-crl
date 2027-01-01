"""Stage 331's graphs, both scans: how often each code finds the true link of a brain measure (400 simulated studies). Group numbers from out/result.json.
python3 fig331.py out/result.json out/graphs331.png"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Arial", "font.size": 14, "figure.facecolor": "white"})
CON, AE, REG, INK, LIGHT = "#0072B2", "#D55E00", "#009E73", "#222222", "#cfcfcf"  # the talk figures' colours
C = json.load(open(sys.argv[1]))["codes"]["both"]
share = {c: C[c]["link found"] for c in ("true", "A", "R", "E")}
rows = sorted(share["R"], key=lambda m: -sum(share[c][m] for c in "ARE"))
label = {"ventricle": "Ventricle", "lesion load": "Lesion load", "grey matter": "Grey matter", "frontal area": "Frontal area", "thalamus": "Thalamus", "hippocampus": "Hippocampus", "entorhinal thickness": "Entorhinal thickness"}
f, ax = plt.subplots(2, 2, figsize=(10.4, 6.9), gridspec_kw={"left": .01, "right": .99, "top": .94, "bottom": .02, "wspace": .06, "hspace": .16})
for a, (c, name, col) in zip(ax.ravel(), (("true", "Measured values", INK), ("A", "Autoencoder", AE), ("R", "Contrastive", CON), ("E", "16 regions", REG))):
    a.set(xlim=(0, 1), ylim=(6.6, -.6)); a.axis("off"); a.set_title(name, fontsize=16, pad=6, loc="center")
    for i, m in enumerate(rows):
        x, y = (.485, .787), (i, 3 + (i - 3) * .55)
        a.text(.345, i, label[m], ha="right", va="center"); a.text(.455, i, f"{100 * share[c][m]:.0f}%", ha="right", va="center")
        a.plot(x, y, color=LIGHT, lw=1, zorder=1); a.plot(x, y, color=col, lw=9 * share[c][m], solid_capstyle="butt", zorder=2)
    a.add_patch(FancyBboxPatch((.785, 3 - 2.05), .2, 4.1, boxstyle="round,pad=0,rounding_size=.03", mutation_aspect=7.2, fc="white", ec=INK, lw=1.2, zorder=3)); a.text(.885, 3, "Treatment\nor outcome", ha="center", va="center", fontsize=13, zorder=4)
f.savefig(sys.argv[2], dpi=200)
print({c: [round(100 * share[c][m]) for m in rows] for c in share}, rows)
