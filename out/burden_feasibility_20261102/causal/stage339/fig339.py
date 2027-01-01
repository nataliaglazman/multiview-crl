"""Stage 339's causal graphs at 1 mm, both scans: how often each code finds the true link of a brain measure (400 simulated studies). Stage 331's fig331.py for this stage's result.
python fig339.py out/result.json out/graphs339.png"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": ["Liberation Sans"], "font.size": 14, "figure.facecolor": "white"})
CON, AE, REG, INK, LIGHT = "#0072B2", "#D55E00", "#009E73", "#222222", "#cfcfcf"  # the talk figures' colours
C = {k.split(";")[0]: v for k, v in json.load(open(sys.argv[1]))["graph codes"].items() if k.endswith("both scans")}
share = {c: C[c]["link found"] for c in ("true", "P1t", "R1", "F16")}
rows = sorted(share["R1"], key=lambda m: -sum(share[c][m] for c in ("P1t", "R1", "F16")))
f, ax = plt.subplots(2, 2, figsize=(10.4, 7.5), gridspec_kw={"left": .01, "right": .99, "top": .855, "bottom": .02, "wspace": .06, "hspace": .18})
f.text(.5, .955, "How often each true link is found", ha="center", fontsize=18, color=INK, fontweight="bold")
f.text(.5, .915, "1 mm scans, T1 and FLAIR together, 400 simulated studies", ha="center", fontsize=14, color="#555555")
for a, (c, name, col) in zip(ax.ravel(), (("true", "True brain measures", INK), ("P1t", "Autoencoder", AE), ("R1", "Contrastive", CON), ("F16", "16 regions", REG))):
    a.set(xlim=(0, 1), ylim=(6.6, -.6)); a.axis("off"); a.set_title(f"{name} (score {C[c]['score'][0]:.2f})".replace("0.", "."), fontsize=16, pad=6, loc="center", color=INK)
    for i, m in enumerate(rows):
        x, y = (.485, .787), (i, 3 + (i - 3) * .55)
        a.text(.345, i, m.capitalize(), ha="right", va="center", color=INK); a.text(.455, i, f"{100 * share[c][m]:.0f}%", ha="right", va="center", color=INK)
        a.plot(x, y, color=LIGHT, lw=1, zorder=1); a.plot(x, y, color=col, lw=9 * share[c][m], solid_capstyle="butt", zorder=2)
    a.add_patch(FancyBboxPatch((.785, 3 - 2.05), .2, 4.1, boxstyle="round,pad=0,rounding_size=.03", mutation_aspect=7.2, fc="white", ec=INK, lw=1.2, zorder=3)); a.text(.885, 3, "Treatment\nor outcome", ha="center", va="center", fontsize=13, zorder=4)
f.savefig(sys.argv[2], dpi=200)
print({c: [round(100 * share[c][m]) for m in rows] for c in share}, rows)
