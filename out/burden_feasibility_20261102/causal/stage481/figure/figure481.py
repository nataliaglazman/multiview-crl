"""Stage 481's picture: agreement of the two codes against what they tell, before and after stage 474's step, and the new network as it is.
Only draws group numbers that are already scored (back/step.json, back/net.json).   python figure481.py STEP.json NET.json OUT.png"""
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRIPS = ("0", "0.1", "0.25", "0.5", "1", "2", "4")
INK, SOFT, GRID, GREY, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#8a8a8a", "#257de0", "#f47230", "#00b894"
PATHS = (("plain", GREY), ("detail", AQUA), ("old", BLUE), ("new", ORANGE))

step, net, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
v = step["values"] | net["values"]
at = {n: [(v[f"{n}|{t}"]["agree"], v[f"{n}|{t}"]["read"]) for t in TRIPS] for n in ("plain", "detail", "old", "new")}
new = at["new"][0]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT})
fig, ax = plt.subplots(figsize=(9.2, 5.9), dpi=170)
ax.grid(color=GRID, lw=.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left", "bottom"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.axvline(at["plain"][0][0], color=SOFT, lw=1.3, ls=(0, (5, 3.5)), zorder=1)
for n, hue in PATHS:
    x, y = zip(*at[n])
    ax.plot(x, y, color=hue, lw=2, solid_capstyle="round", zorder=2)
    ax.scatter(x[1:], y[1:], s=20, color=hue, edgecolor="white", lw=1, zorder=3)
    ax.scatter(x[:1], y[:1], s=105 if n != "new" else 210, color=hue, edgecolor="white", lw=1.6, zorder=4 if n != "new" else 6)
say = lambda text, xy, dx, dy, **k: ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", zorder=7, **k)
say("Agnostic network", at["old"][0], -4, -13, ha="left", va="top", weight="bold")
say("Hand-made fine-detail task", at["detail"][0], -4, 13, ha="left", weight="bold")
say("Usual contrastive", at["plain"][0], -10, -4, ha="right", va="center", weight="bold")
say("New network,\nalignment built in", at["new"][3], 8, 7, ha="left", weight="bold")
ax.set_xlim(.18, .86)
ax.set_ylim(.225, .345)
ax.text(at["plain"][0][0] + .006, .3412, f"usual network's agreement ({at['plain'][0][0]:.2f})", color=SOFT, fontsize=9.5)
ax.set_xlabel("How well a person's T1 and FLAIR codes agree (R²)", labelpad=8)
ax.set_ylabel("How well the 253 brain measures are read (R²)", labelpad=8)
fig.suptitle(sys.argv[4] if len(sys.argv) > 4 else "Alignment built into training, against alignment added afterwards", x=.075, y=.975, ha="left", fontsize=14, weight="bold")
fig.text(.075, .908, "Large circle: the network as trained. Small dots: more and more of the alignment step added after training.\n272 people the networks never saw; one training run each.", ha="left", va="center", fontsize=10, color=SOFT)
fig.subplots_adjust(left=.085, right=.975, top=.86, bottom=.105)
fig.savefig(out)
with open(out.replace(".png", ".csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(("network", "trips", "agreement", "reading"))
    w.writerows((n, t, round(a, 4), round(r, 4)) for n in at for t, (a, r) in zip(TRIPS, at[n]))
