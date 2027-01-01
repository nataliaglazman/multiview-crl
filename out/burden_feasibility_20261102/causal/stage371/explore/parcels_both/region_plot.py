"""Exploratory: reading (R2) of each FreeSurfer measure from both scans at 1 mm. Values and intervals come from rows.txt; nothing is scored here."""
import csv, json, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = {m["name"]: m["what"] for m in json.load(open("../../measures371.json"))["measures"]}
rows = {}
for l in open("rows.txt"):
    if l.startswith('"'):
        k, v = json.loads("[" + l.strip().replace('":', '",', 1) + "]")
        rows[k] = v
def nice(k):
    n = M["ST" + re.match(r"\d+", k)[0] + k[-2:]]
    n = re.sub(" (thick|vol|area)$", "", n).replace("WMHypoIntensities", "White matter lesions (T1)")
    if "+" in k: n = re.sub("^Left", "", n)
    n = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n)
    n = n if n[:2].isupper() else n[0].upper() + n[1:].lower()
    for a, b in (("gm", "grey matter"), ("wm", "white matter"), ("dc", "diencephalon"), ("(t1)", "(T1)"), ("Csf", "CSF"), ("Supra tentorial", "Supratentorial"), ("Bankssts", "Banks of sup. temporal sulcus")):
        n = re.sub(r"(?<!\w)" + re.escape(a) + r"(?!\w)", b, n)
    return n
one = {k: v for k, v in rows.items() if re.match(r"\d", k)}
assert sum(2 if "+" in k else 1 for k in one) == 248  # the 5 one-side totals of cortex and white matter are not in rows.txt; the both-side totals are
S = [("Autoencoder, whole brain", 2, "#f47230", "s"), ("Contrastive, whole brain", 1, "#257de0", "o"), ("Contrastive, 16 regions", 0, "#00b894", "D")]
val = lambda v: (v[0], v[1], v[3])
order = sorted((k for k in one if k.endswith("SV")), key=lambda k: one[k][1])
cort = sorted((k[:-2] for k in one if k.endswith("CV")), key=lambda k: sum(one[k + s][1] for s in ("CV", "SA", "TA") if k + s in one))
assert all(k + s in one for k in cort for s in ("CV", "SA", "TA"))
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(17, 10.5), facecolor="#fcfcfb")
g = fig.add_gridspec(1, 5, width_ratios=[1.25, .62, 1, 1, 1], wspace=.08, left=.135, right=.985, top=.85, bottom=.06)
panels = [("Volumes inside the brain", order, 0), ("Cortex: volume", [k + "CV" for k in cort], 2), ("Cortex: surface area", [k + "SA" for k in cort], 3), ("Cortex: thickness", [k + "TA" for k in cort], 4)]
out = []
for t, ks, c in panels:
    a = fig.add_subplot(g[0, c], facecolor="#fcfcfb")
    for y, k in enumerate(ks):
        v = one[k]; x = val(v)
        a.plot([min(x), max(x)], [y, y], color="#d5d4cf", lw=1.5, zorder=1)
        clear = {0: v[6] > 0 or v[7] < 0, 1: v[10] > 0 or v[11] < 0, 2: True}
        for n, i, col, mk in S:
            a.plot(x[i], y, mk, ms=6, mec=col, mew=1.4, mfc=col if clear[i] else "#fcfcfb", zorder=2 + i)
        out.append([t, nice(k), "left and right averaged" if "+" in k else "single", *x, *v[10:12], *v[6:8]])
    a.set_yticks(range(len(ks)), [nice(k) for k in ks] if c in (0, 2) else [])
    a.set_ylim(-.8, len(ks) - .2); a.set_xlim(-.03, .92 if c == 0 else .56)
    a.set_title(t, loc="left", fontsize=11, color="#0b0b0b", weight="bold")
    a.grid(axis="x", color="#e8e7e3", lw=.8); a.set_axisbelow(True); a.tick_params(length=0, colors="#52514e")
    a.axvline(0, color="#b5b4ae", lw=.8); a.set_xlabel("Reading in 272 new people (R²)", color="#52514e")
    for s in a.spines.values(): s.set_visible(False)
h = [plt.Line2D([], [], marker=m, color=c, ls="", ms=8, label=n) for n, _, c, m in S]
h.append(plt.Line2D([], [], marker="o", color="#52514e", mfc="#fcfcfb", ls="", ms=8, label="Hollow: not clearly different from the autoencoder"))
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(.01, .925), ncol=4, frameon=False, fontsize=10.5)
fig.text(.015, .965, "How well each brain measure is read from T1 and FLAIR together, 1 mm models", fontsize=15, weight="bold", color="#0b0b0b")
fig.text(.015, .938, "Middle of three training runs. Left and right averaged. Scans joined side by side for the autoencoder and the 16-region model, averaged for the whole-brain contrastive model.", fontsize=10, color="#52514e")
fig.savefig("region_reading.png", dpi=200, facecolor=fig.get_facecolor())
w = csv.writer(open("region_reading.csv", "w"))
w.writerow(["group", "measure", "sides", "contrastive_16_regions", "contrastive_whole_brain", "autoencoder", "whole_minus_ae_low", "whole_minus_ae_high", "regions_minus_ae_low", "regions_minus_ae_high"]); w.writerows(out)
for t, ks, _ in panels:
    V = [one[k] for k in ks]
    print(t, len(V), "whole>ae clear", sum(v[10] > 0 for v in V), "ae>whole clear", sum(v[11] < 0 for v in V), "whole higher", sum(v[1] > v[3] for v in V), "| regions>ae clear", sum(v[6] > 0 for v in V), "ae>reg clear", sum(v[7] < 0 for v in V), "higher", sum(v[0] > v[3] for v in V))
for n, j in (("whole-ae", lambda v: v[1] - v[3]), ("reg-ae", lambda v: v[0] - v[3])):
    s = sorted(one, key=lambda k: j(one[k])); print(n, [(nice(k) + k[-2:], round(j(one[k]), 3)) for k in s[:4] + s[-6:]])
