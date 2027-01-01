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
fig = plt.figure(figsize=(17, 11), facecolor="#fcfcfb")
g = fig.add_gridspec(1, 5, width_ratios=[1.25, .62, 1, 1, 1], wspace=.08, left=.135, right=.985, top=.85, bottom=.06)
panels = [("Volumes inside the brain", order, 0), ("Cortex: volume", [k + "CV" for k in cort], 2), ("Cortex: surface area", [k + "SA" for k in cort], 3), ("Cortex: thickness", [k + "TA" for k in cort], 4)]
D = [("Gain over the whole-brain autoencoder", 3, 6, "#f47230", "s", -.18), ("Gain over the whole-brain contrastive model", 1, 4, "#257de0", "o", .18)]
tot = {}
for t, ks, c in panels:
    a = fig.add_subplot(g[0, c], facecolor="#fcfcfb")
    a.axvline(0, color="#52514e", lw=1)
    for n, i, j, col, mk, dy in D:
        for y, k in enumerate(ks):
            v = one[k]; lo, hi = v[j], v[j + 1]
            a.plot([lo, hi], [y + dy] * 2, color=col, lw=1.3, alpha=.55)
            a.plot(v[0] - v[i], y + dy, mk, ms=4.8, mec=col, mew=1.2, mfc=col if lo > 0 or hi < 0 else "#fcfcfb", zorder=3)
        r = [len(ks), sum(one[k][0] > one[k][i] for k in ks), sum(one[k][j] > 0 for k in ks), sum(one[k][j + 1] < 0 for k in ks)]
        print(t, n, "n, higher, clearly higher, clearly lower", r); tot[n] = [p + q for p, q in zip(tot.get(n, [0] * 4), r)]
    a.set_yticks(range(len(ks)), [nice(k) for k in ks] if c in (0, 2) else [])
    a.set_ylim(-.8, len(ks) - .2); a.set_xlim((-.27, .47) if c == 0 else (-.13, .27))
    a.set_title(t, loc="left", fontsize=11, color="#0b0b0b", weight="bold")
    a.grid(axis="x", color="#e8e7e3", lw=.8); a.set_axisbelow(True); a.tick_params(length=0, colors="#52514e")
    a.set_xlabel("Difference in reading (R²)", color="#52514e")
    for s in a.spines.values(): s.set_visible(False)
print(tot)
for n, i, *_ in D:
    s = sorted(one, key=lambda k: one[k][0] - one[k][i]); print(n, [(nice(k) + " " + k[-2:], one[k][0], one[k][i]) for k in s[:4] + s[-6:]])
h = [plt.Line2D([], [], marker=m, color=c, ls="-", ms=7, label=n) for n, _, _, c, m, _ in D]
h.append(plt.Line2D([], [], marker="o", color="#52514e", mfc="#fcfcfb", ls="", ms=7, label="Hollow: the 95% interval includes 0"))
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(.01, .925), ncol=3, frameon=False, fontsize=10.5)
fig.text(.015, .965, "What the 16-region contrastive model gains over the whole-brain models, T1 and FLAIR together, 1 mm", fontsize=15, weight="bold", color="#0b0b0b")
fig.text(.015, .938, "Right of 0: the 16-region model reads the measure better. 272 new people, middle of three training runs, left and right averaged, lines are 95% intervals.", fontsize=10, color="#52514e")
fig.savefig("region_gain.png", dpi=200, facecolor=fig.get_facecolor())
