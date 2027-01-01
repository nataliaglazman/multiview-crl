"""How far the 1 mm, 512-unit contrastive code reads each FreeSurfer region better than the autoencoder's, against the region's size. Group results only.
Reads: stage 313's saved parts (kernel readout, 272 new people, three runs; the 192 measures of stages 313 to 328). Sizes: sizes.py. Made after seeing the averages: a description, no rule."""
import csv, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

H = Path(__file__).resolve().parent
sets = json.loads((H.parent / "causal/stage328/sets328.json").read_text()); names = json.loads((H.parent / "causal/stage187/measure_names.json").read_text())
size = {k: v["median"] for k, v in json.loads((H / "data/sizes.json").read_text())["measures"].items()}
kind = {x: t for t, v in sets["types"].items() for x in v}
PANELS = {"Cortex, volume": ["Cortex volume"], "Cortex, surface area": ["Cortex surface area"], "Cortex, thickness": ["Cortex thickness"],
          "Below the cortex": ["Deep grey, brainstem", "Hippocampus, amygdala", "Cerebellum", "Corpus callosum", "Ventricles and fluid"]}
TOTAL = {"ST28SA"}  # the surface of a whole hemisphere; the eight whole-brain totals and lesion load are left out by type


# which two codes: (first, second, axis label, title, line under the title, file, both scans too)
VERSIONS = {
    "whole": ("R1", "P1", "R² contrastive − R² autoencoder", "Contrastive lead over the autoencoder by region size, ADNI 1 mm, 512 units", "Above 0 the contrastive code reads the region better.", "lead_by_region_size_1mm_c512", True),
    "regional": ("F16", "P1", "R² regional − R² autoencoder", "Regional contrastive codes against the whole-brain autoencoder, ADNI 1 mm, 512 units", "Above 0 the code of 16 regions (32 units each) reads the region better.", "lead_by_region_size_1mm_regional_vs_autoencoder", False),
    "cut": ("F16", "R1in330", "R² regional − R² whole-brain", "What cutting into regions adds to contrastive codes, ADNI 1 mm, 512 units", "Above 0 the code of 16 regions reads it better than whole-brain.", "lead_by_region_size_1mm_regional_vs_whole_brain", False)}
FIRST, SECOND, YLABEL, TITLE, SUB, FILE, BOTH = VERSIONS[sys.argv[1] if len(sys.argv) > 1 else "whole"]


def reads(code, how):
    with np.load(H / f"data/read_{code}_{how}.npz") as d:
        return list(d["names"]), np.concatenate([d["r2"][:, None], d["boot"].astype(float)], 1)  # runs, 1 + resamples, measures


def table(hc, ha):
    at = lambda k: [list(reads(k, "T1")[0]).index(x) for x in keep]
    get = lambda c, h: np.median(np.mean([reads(c, x)[1] for x in h], 0), 0)  # the scans averaged within a run, then the middle run
    c, a = get(FIRST, hc), get(SECOND, ha)
    keep = [x for x in sets["average"] if any(kind[x] in v for v in PANELS.values()) and x not in TOTAL]
    ml = np.array([size[x if x.endswith("SV") else x[:-2] + "CV"] for x in keep]) / 1000
    return keep, ml, c[:, at(FIRST)], a[:, at(SECOND)]


rho = lambda x, y: float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
def with_ci(x, d, j):
    r = [rho(x[j], row[j]) for row in d]
    return r[0], *np.quantile(r[1:], [.025, .975])


keep, ml, c, a = table(("T1", "FLAIR"), ("T1", "FLAIR"))
d = c - a
where = {p: np.array([i for i, x in enumerate(keep) if kind[x] in v]) for p, v in PANELS.items()}
every = np.arange(len(keep))
print(len(keep), "measures; mean lead %.3f; ahead in %d" % (d[0].mean(), (d[0] > 0).sum()))
def report(tag, d, c, a):
    for p, j in {"all": every, **where}.items():
        lo, hi = (np.array_split(j[np.argsort(ml[j])], 3)[i] for i in (0, 2))
        print(tag, p, len(j), "rho %.2f [%.2f, %.2f]" % with_ci(ml, d, j), "| lead smallest third %.3f, largest third %.3f" % (d[0, lo].mean(), d[0, hi].mean()), "| R2 contrastive small %.2f large %.2f" % (c[0, lo].mean(), c[0, hi].mean()), "| rho(size,R2 con) %.2f, (size,R2 ae) %.2f" % (rho(ml[j], c[0, j]), rho(ml[j], a[0, j])))
report("one scan", d, c, a)
if BOTH: _, _, c2, a2 = table(("average",), ("both",)); report("both scans", c2 - a2, c2, a2)

full = [reads(x, h)[1][:, 0] for x, h in ((FIRST, "T1"), (FIRST, "FLAIR"), (SECOND, "T1"), (SECOND, "FLAIR"))]
at = [[reads(k, "T1")[0].index(x) for x in sets["average"]] for k in (FIRST, SECOND)]
print("all 192 (stage 328 saved .0734 for R1 - P1; stage 330 has .342 for F16): first %.4f, second %.4f, lead %.4f" % tuple(f(np.median((full[0] + full[1]) / 2, 0)[at[0]].mean(), np.median((full[2] + full[3]) / 2, 0)[at[1]].mean()) for f in (lambda x, y: x, lambda x, y: y, lambda x, y: x - y)))
#.median((full[0] + full[1]) / 2, 0) - np.median((full[2] + full[3]) / 2, 0))[at].mean())
for p, j in where.items():  # is it size, or only how readable the region is at all?
    m = (c[0, j] + a[0, j]) / 2; A, B, C = rho(ml[j], d[0, j]), rho(ml[j], m), rho(d[0, j], m)
    print(p, "lead with readability %.2f; lead with size at equal readability %.2f" % (C, (A - B * C) / np.sqrt((1 - B * B) * (1 - C * C))))
INK, SOFT, GRID, BLUE, SURFACE = "#191919", "#666666", "#e7e7e7", "#257de0", "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
for ax, (p, j) in zip(axes.flat, where.items()):
    fluid = np.array([kind[keep[i]] == "Ventricles and fluid" for i in j])
    ax.axhline(0, color=SOFT, lw=1); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.scatter(ml[j][~fluid], d[0, j][~fluid], s=42, color=BLUE, edgecolor=SURFACE, lw=1.2, label="tissue")
    if fluid.any():
        ax.scatter(ml[j][fluid], d[0, j][fluid], s=38, facecolor=SURFACE, edgecolor=BLUE, lw=1.6, label="fluid, choroid plexus")
        ax.legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.02, .985), ncol=2, columnspacing=1, handletextpad=.1, labelcolor=SOFT)
    ax.set_xscale("log"); ax.set_xlim(*((.3, 80) if p == "Below the cortex" else (.7, 26))); ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5))); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.spines[["top", "right"]].set_visible(False)
    r = with_ci(ml, d, j)
    ax.set_title(f"{p} ({len(j)})", loc="left", fontsize=11, fontweight="bold")
    ax.text(.02, .985, f"rank correlation {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]", transform=ax.transAxes, va="top", fontsize=9, color=SOFT)
    order = j[np.argsort(d[0, j])]
    for i in [order[-1], order[0]]:
        n = names[keep[i]].replace("Left", "L ").replace("Right", "R ")
        ax.annotate(n.rsplit(" ", 1)[0] if n.endswith((" vol", " area", " thick")) else n, (ml[i], d[0, i]), xytext=(6, 5 if i == order[-1] else -16) if ml[i] < np.median(ml[j]) else (-6, 5 if i == order[-1] else -16), ha="left" if ml[i] < np.median(ml[j]) else "right", textcoords="offset points", fontsize=8, color=SOFT, path_effects=[matplotlib.patheffects.withStroke(linewidth=3, foreground=SURFACE)])
for ax in axes[1]: ax.set_xlabel("size of the region, mL (log scale)")
for ax in axes[:, 0]: ax.set_ylabel(YLABEL)
lo, hi = d[0].min(), d[0].max(); axes[0, 0].set_ylim(lo - .05, hi + .11)
fig.suptitle(TITLE, x=.01, ha="left", fontsize=13, fontweight="bold")
fig.text(.01, .935, SUB + " One scan (T1 and FLAIR averaged), 272 new people, middle of three runs.", fontsize=9.5, color=SOFT)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(H / f"{FILE}.png", dpi=200)
with open(H / f"{FILE}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["measure", "name", "type", "region_ml", *(("r2_contrastive", "r2_autoencoder") if BOTH else ("r2_regional", "r2_autoencoder" if SECOND == "P1" else "r2_whole_brain_contrastive")), "difference", "low", "high"])
    for i, x in enumerate(keep): w.writerow([x, names[x], kind[x], round(ml[i], 3), *(round(float(v), 4) for v in (c[0, i], a[0, i], d[0, i], *np.quantile(d[1:, i], [.025, .975])))])
