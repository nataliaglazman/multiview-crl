"""Exploratory, 27 Dec 2026, for the user's question: saved readings (1 mm, one scan, 272 new people) of all 253 measures against the size of the structure. No bias number is used.
  python size_plot.py TABLE.csv MEANS.txt OUT_DIR"""
import json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pathlib import Path
C = Path(__file__).resolve().parents[2]
t = pd.read_csv(sys.argv[1]).set_index("code")
m = {a: float(b) for a, b, _ in (l.split() for l in open(sys.argv[2]) if l[0] != "#")}
d = json.load(open(C / "stage330/score_r2.json"))
t["regions"] = pd.Series(d["tables"]["whole"]["per_measure"]["F16"], index=d["names"])
t = t.rename(columns={"mm1_contrastive_one": "whole", "mm1_autoencoder_long_one": "auto"})
size = lambda c: m["ST150SV"] if c == "ST28SA" else m[c if c.endswith("SV") else c[:-2] + "CV"] # the hemisphere's white matter area: its white matter volume
t["mm3"] = [size(c) for c in t.index]
assert t[["mm3", "regions", "whole", "auto"]].notna().all().all() and len(t) == 253
t["regions_gain"], t["contrastive_gain"] = t.regions - t.whole, t.whole - t.auto
out = Path(sys.argv[3]); t[["measure", "family", "in_84", "mm3", "regions", "whole", "auto"]].round(4).to_csv(out / "size_reading.csv")
F = ["volumes inside the brain", "cortical volume", "cortical area", "cortical thickness"]
T = ["Volumes inside the brain", "Cortical volume", "Cortical area", "Cortical thickness"]
A = [("regions", "#257de0", "16 regions, contrastive"), ("whole", "#f47230", "Whole brain, contrastive"), ("auto", "#00b894", "Whole-brain autoencoder")]
B = [("regions_gain", "#6a4ce2", "Regions minus whole brain (both contrastive)"), ("contrastive_gain", "#f2a600", "Contrastive minus autoencoder (both whole brain)")]
def smooth(x, y):
    g = np.linspace(*np.quantile(x, [.03, .97]), 60); h = .45 * x.std() + .05
    w = np.exp(-.5 * ((g[:, None] - x) / h) ** 2); return g, (w * y).sum(1) / w.sum(1)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#cccccc"})
fig, ax = plt.subplots(2, 4, figsize=(15, 8.2), sharey="row", sharex="col", gridspec_kw={"height_ratios": [1.25, 1], "hspace": .3, "wspace": .08})
for j, (f, title) in enumerate(zip(F, T)):
    s = t[t.family == f]; x = np.log10(s.mm3.values)
    for i, set_ in enumerate((A, B)):
        a = ax[i, j]; a.grid(axis="y", color="#ececec", lw=.8); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
        if i: a.axhline(0, color="#666666", lw=1)
        for k, col, lab in set_:
            a.scatter(s.mm3, s[k], s=20, color=col, alpha=.4, lw=0)
            g, y = smooth(x, s[k].values); a.plot(10 ** g, y, color="white", lw=4.5); a.plot(10 ** g, y, color=col, lw=2.2, label=lab)
        a.set_xscale("log")
    ax[0, j].set_title(f"{title} ({len(s)})", loc="left", fontsize=11, fontweight="bold")
    ax[1, j].set_xlabel("average size, mm³" if j == 0 else "average volume of the same region, mm³")
    r = [spearmanr(s.mm3, s[k]) for k in ("regions", "whole", "auto", "regions_gain", "contrastive_gain")]
    print(title, " ".join(f"{q[0]:+.2f} (p {q[1]:.3f})" for q in r), "| medians", s[["regions", "whole", "auto"]].median().round(3).tolist())
    c = np.median(x); print("   small half / large half mean:", *(f"{k} {s[k][x <= c].mean():.3f}/{s[k][x > c].mean():.3f}" for k in ("regions", "whole", "auto", "regions_gain", "contrastive_gain")))
print("all", *(f"{k} {spearmanr(t.mm3, t[k])[0]:+.2f}" for k in ("regions", "whole", "auto", "regions_gain", "contrastive_gain")))
v = t[t.family == F[0]]
for code, dx, dy, ha, name in (("ST9SV", -4, 8, "center", "4th ventricle"), ("ST128SV", 7, -3, "left", "lesion load"), ("ST37SV", 8, -3, "left", "lateral ventricle"), ("ST125SV", 6, 7, "left", "vessel"), ("ST101SV", 0, -13, "center", "pallidum")):
    ax[0, 0].annotate(name, (v.mm3[code], v.regions[code]), (dx, dy), textcoords="offset points", fontsize=8, color="#666666", ha=ha)
ax[0, 0].set_ylabel("reading (R²) on 272 new people"); ax[1, 0].set_ylabel("difference in R²")
for i in (0, 1): fig.legend(*ax[i, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.12, .935 if i == 0 else .472), ncol=3, frameon=False, fontsize=10)
fig.suptitle("Do bigger structures read better, and which code gains where?", x=.125, y=.985, ha="left", fontsize=14, fontweight="bold")
fig.text(.125, .01, "One dot per FreeSurfer measure; lines are smoothed averages. 1 mm networks, one scan (T1 and FLAIR averaged), middle of three runs. Size: mean over all ADNI visits in the FreeSurfer table.\nThe autoencoder was trained as long as the contrastive model. No intervals; exploratory.", fontsize=8.5, color="#666666", va="bottom")
fig.subplots_adjust(top=.86, bottom=.125, left=.055, right=.985)
for tx in (fig.texts + [fig._suptitle]): tx.set_x(.055)
for l in fig.legends: l.set_bbox_to_anchor((.05, l.get_bbox_to_anchor()._bbox.y0 if False else (.955 if l is fig.legends[0] else .475)))
fig.savefig(out / "size_reading.png", dpi=200)
