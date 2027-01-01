"""Stage 360's main picture: how often each method finds the difference between two groups of ADNI people AND names it rightly, one row per brain measure. Draws from result.json, never re-scores; ships a .csv twin.

  python plot360.py out/result.json OUTDIR
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 10, "text.color": "#191919"})
main, things = d["made up"]["0|400"], [t[0].upper() + t[1:] for t in d["things"]]
get = lambda k, scan: np.mean([[row[1] for row in main["single" if k in ("U2", "V2") else "count"][f"{k}|{scan}|{r}"]] for r in (("0",) if k == "P" else ("42", "1", "2"))], 0)  # noqa: E731
unit = max(("U2", "V2"), key=lambda k: get(k, "T1").mean())
SHOW = [("C2", "Contrastive", "#257de0", "o"), ("A2", "Autoencoder", "#f47230", "o"), (unit, "Contrastive, one unit at a time\n(the ICLR 2026 paper's way)", "#00b894", "D"), ("P", "Plain patterns, no network", "#8a8a8a", "s")]
order = np.argsort(get("C2", "T1"))
fig, ax = plt.subplots(1, 2, figsize=(11.6, 6.6), sharey=True)
fig.subplots_adjust(left=0.215, right=0.985, top=0.855, bottom=0.095, wspace=0.06)
rows = []
for a, scan, title in zip(ax, ("T1", "both"), ("From the T1 scan alone", "From both scans, T1 and FLAIR")):
    values = {k: get(k, scan) for k, *_ in SHOW}
    for y, i in enumerate(order):
        x = [values[k][i] for k, *_ in SHOW]
        a.plot([min(x), max(x)], [y, y], color="#d9d9d9", lw=2, zorder=1, solid_capstyle="round")
    a.axhspan(-2.15, -1.15, color="#f5f5f5", zorder=0)
    for k, label, colour, mark in SHOW[::-1]:
        a.scatter(values[k][order], range(len(order)), s=74 if mark == "o" else 52, color=colour, marker=mark, edgecolors="white", linewidths=1.4, zorder=3, label=label)
        a.scatter([values[k].mean()], [-1.65], s=74 if mark == "o" else 52, color=colour, marker=mark, edgecolors="white", linewidths=1.4, zorder=3)
        rows += [[title, label.replace("\n", " "), things[i], round(float(values[k][i]), 4)] for i in order[::-1]] + [[title, label.replace("\n", " "), "Average of the twelve", round(float(values[k].mean()), 4)]]
    a.set_xlim(-0.02, 1.02)
    a.set_ylim(-2.3, len(order) - 0.4)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"], color="#666666")
    a.grid(axis="x", color="#ececec", lw=0.8)
    a.set_axisbelow(True)
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title(title, loc="left", fontsize=11, fontweight="semibold", pad=8)
ax[0].set_yticks([-1.65] + list(range(len(order))), ["Average of the twelve"] + [things[i] for i in order], color="#191919")
ax[0].get_yticklabels()[0].set_fontweight("semibold")
fig.text(0.6, 0.02, "Made-up trials in which the difference was found and named rightly", color="#444444", ha="center")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(0.205, 0.995), ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.6, fontsize=10)
fig.savefig(out / "adni-found-and-named.png", dpi=200, facecolor="white")
with open(out / "adni-found-and-named.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scans", "method", "what differs", "share of 400 trials found and named rightly (mean of the training runs)"])
    w.writerows(rows)
print("one unit at a time:", unit, "; written to", out)
