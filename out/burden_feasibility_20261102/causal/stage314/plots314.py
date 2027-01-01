"""The picture of stage 312 again, with the both-scans half read each model's best way (stage 314). Group results only. python3 plots314.py"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
one, new = json.load(open("out312/result.json"))["types"], json.load(open("out314/result.json"))["ahead by width"]
rows = [("White-matter lesions", "Lesions"), ("Hippocampus, amygdala", "Hippocampus, amygdala"), ("Corpus callosum", "Corpus callosum"), ("Ventricles and fluid", "Ventricles"), ("Whole-brain totals", "Whole-brain size"), ("Deep grey, brainstem", "Deep grey matter"), ("Cortex volume", "Cortex volume"), ("Cortex surface area", "Cortex surface area"), ("Cortex thickness", "Cortex thickness"), ("Cerebellum", "Cerebellum")]
W = ("512", "256", "128", "64"); INK, SOFT, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]; num = lambda v: "0" if abs(v) < .005 else f"{v:+.2f}".replace("0.", ".").replace("-", "−")
cmap = LinearSegmentedColormap.from_list("d", [ORANGE, "#f3f3f3", BLUE]); norm = Normalize(-.10, .10)
fig, ax = plt.subplots(figsize=(8.4, 6.9), dpi=200); fig.subplots_adjust(left=.305, right=.98, top=.868, bottom=.05); gap = .35
X = lambda j: j + (gap if j > 3 else 0); cols = [(h, w) for h in ("one", "both") for w in W]
for i, (g, lab) in enumerate(rows):
    for j, (h, w) in enumerate(cols):
        v = one[g]["one"][w]["lead"][0] if h == "one" else new[w][g][0]; ax.add_patch(plt.Rectangle((X(j) + .03, i + .04), .94, .92, facecolor=cmap(norm(v)), edgecolor="none"))
        ax.text(X(j) + .5, i + .5, num(v), ha="center", va="center", fontsize=12.5, color="white" if abs(v) >= .088 and v > 0 else INK)
    ax.text(-.12, i + .5, lab, ha="right", va="center", fontsize=12.5, color=INK)
for j, (h, w) in enumerate(cols): ax.text(X(j) + .5, -.16, w, ha="center", va="bottom", fontsize=11.5, color=SOFT)
for a, t in ((0, "One scan"), (4, "Both scans, best way")): ax.text(X(a) + 2, -.72, t, ha="center", va="bottom", fontsize=14, color=INK, fontweight="bold")
ax.text(-.12, -.16, "Units in the code", ha="right", va="bottom", fontsize=11.5, color=SOFT); ax.set_xlim(-.02, 8 + gap + .02); ax.set_ylim(len(rows) + .02, -1.15); ax.axis("off")
fig.text(.03, .958, "Which model reads each brain feature better?", fontsize=17, fontweight="bold", color=INK, va="center")
for x, c, t in ((.03, BLUE, "Contrastive better"), (.32, ORANGE, "Autoencoder better"), (.62, "#f3f3f3", "About even")):
    fig.patches.append(plt.Rectangle((x, .888), .024, .024, transform=fig.transFigure, facecolor=c, edgecolor="#cccccc" if c == "#f3f3f3" else "none", lw=.6)); fig.text(x + .034, .900, t, fontsize=12.5, color=INK, va="center")
fig.text(.03, .018, "Numbers are the average lead in R², on people neither model was trained on.", fontsize=10.5, color=SOFT, va="center"); fig.savefig("contrastive_vs_autoencoder_best_way.png", facecolor="white")
