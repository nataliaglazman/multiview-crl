"""Two simple pictures from stage 312's group results: who reads each feature better (four widths), and which model changes as the code narrows."""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
d = json.load(open("out312/" + sys.argv[1])); T = d["types"]
rows = [("White-matter lesions", "Lesions"), ("Hippocampus, amygdala", "Hippocampus, amygdala"), ("Corpus callosum", "Corpus callosum"), ("Ventricles and fluid", "Ventricles"), ("Whole-brain totals", "Whole-brain size"), ("Deep grey, brainstem", "Deep grey matter"), ("Cortex volume", "Cortex volume"), ("Cortex surface area", "Cortex surface area"), ("Cortex thickness", "Cortex thickness"), ("Cerebellum", "Cerebellum")]
W = ("512", "256", "128", "64"); INK, SOFT, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]; num = lambda v: "0" if abs(v) < .005 else f"{v:+.2f}".replace("0.", ".").replace("-", "−")
# 1. who reads it better
cmap = LinearSegmentedColormap.from_list("d", [ORANGE, "#f3f3f3", BLUE]); norm = Normalize(-.10, .10)
fig, ax = plt.subplots(figsize=(8.4, 6.9), dpi=200); fig.subplots_adjust(left=.305, right=.98, top=.868, bottom=.05); gap = .35
X = lambda j: j + (gap if j > 3 else 0); cols = [(h, w) for h in ("one", "both") for w in W]
for i, (g, lab) in enumerate(rows):
    for j, (h, w) in enumerate(cols):
        v = T[g][h][w]["lead"][0]; ax.add_patch(plt.Rectangle((X(j) + .03, i + .04), .94, .92, facecolor=cmap(norm(v)), edgecolor="none"))
        ax.text(X(j) + .5, i + .5, num(v), ha="center", va="center", fontsize=12.5, color="white" if v >= .088 else INK)
    ax.text(-.12, i + .5, lab, ha="right", va="center", fontsize=12.5, color=INK)
for j, (h, w) in enumerate(cols): ax.text(X(j) + .5, -.16, w, ha="center", va="bottom", fontsize=11.5, color=SOFT)
for a, t in ((0, "One scan"), (4, "Both scans")): ax.text(X(a) + 2, -.72, t, ha="center", va="bottom", fontsize=14, color=INK, fontweight="bold")
ax.text(-.12, -.16, "Units in the code", ha="right", va="bottom", fontsize=11.5, color=SOFT); ax.set_xlim(-.02, 8 + gap + .02); ax.set_ylim(len(rows) + .02, -1.15); ax.axis("off")
fig.text(.03, .958, "Which model reads each brain feature better?", fontsize=17, fontweight="bold", color=INK, va="center")
for x, c, t in ((.03, BLUE, "Contrastive better"), (.32, ORANGE, "Autoencoder better"), (.62, "#f3f3f3", "About even")):
    fig.patches.append(plt.Rectangle((x, .888), .024, .024, transform=fig.transFigure, facecolor=c, edgecolor="#cccccc" if c == "#f3f3f3" else "none", lw=.6)); fig.text(x + .034, .900, t, fontsize=12.5, color=INK, va="center")
fig.text(.03, .018, "Numbers are the average lead in R², on people neither model was trained on.", fontsize=10.5, color=SOFT, va="center"); fig.savefig("contrastive_vs_autoencoder.png", facecolor="white")
# 2. each model's own score, as a change from its 512-unit code, both scans
show = [("White-matter lesions", "Lesions"), ("Hippocampus, amygdala", "Hippocampus, amygdala"), ("Corpus callosum", "Corpus callosum"), ("Ventricles and fluid", "Ventricles"), ("Cortex volume", "Cortex volume"), ("Cortex surface area", "Cortex surface area")]
ys = [T[g]["both"][w]["change"][c][0] for g, _ in show for w in W for c in "RA"]; lo = min(ys) - .03; hi = max(max(ys) + .02, .04)
fig, axs = plt.subplots(2, 3, figsize=(8.4, 5.9), dpi=200, sharex=True, sharey=True); fig.subplots_adjust(left=.085, right=.975, top=.80, bottom=.13, hspace=.34, wspace=.10)
for k, (ax, (g, lab)) in enumerate(zip(axs.flat, show)):
    ax.axhline(0, color="#bbbbbb", lw=1, zorder=1); ends = {c: T[g]["both"]["64"]["change"][c][0] for c in "RA"}
    for c, col in (("A", ORANGE), ("R", BLUE)):
        y = [T[g]["both"][w]["change"][c][0] for w in W]; ax.plot(range(4), y, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.2, zorder=3, clip_on=False)
        up = ends[c] > ends["A" if c == "R" else "R"] or (ends["A"] == ends["R"] and c == "R"); ax.annotate(num(ends[c]), (3, ends[c]), xytext=(0, 9 if up else -9), textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=10.5, color=INK)
    ax.set_title(lab, fontsize=12.5, color=INK, loc="left", pad=6); ax.set_xticks(range(4), W); ax.set_xlim(-.25, 3.35); ax.set_ylim(lo, hi); ax.tick_params(length=0, labelsize=10.5, colors=SOFT)
    for s in ax.spines.values(): s.set_visible(False)
    ax.yaxis.set_major_formatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.2f}".replace("0.", ".").replace("-", "−")); ax.grid(axis="y", color="#eeeeee", lw=.8); ax.set_axisbelow(True)
fig.text(.03, .955, "What each model loses as its code gets narrower", fontsize=17, fontweight="bold", color=INK, va="center")
for x, c, t in ((.03, BLUE, "Contrastive"), (.21, ORANGE, "Autoencoder")): fig.patches.append(plt.Rectangle((x, .885), .024, .024, transform=fig.transFigure, facecolor=c, edgecolor="none")); fig.text(x + .034, .897, t, fontsize=12.5, color=INK, va="center")
fig.text(.03, .025, "Change in R² against the same model with 512 units, reading both scans. Across: units in the code.", fontsize=10.5, color=SOFT, va="center"); fig.savefig("what_each_model_loses.png", facecolor="white")
