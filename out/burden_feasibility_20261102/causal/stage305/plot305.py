"""Stage 305's result as a picture: overall, then per brain region (score.json's saved per-measure reads; nothing is re-scored).

    python plot305.py [OUT.png]      # writes OUT.png and OUT.csv (every one of the 253 measures)
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a9a"
INK, SOFT, RULE = "#191919", "#666666", "#e6e6e6"
CORTEX = {
    "Frontal": ("SuperiorFrontal", "RostralMiddleFrontal", "CaudalMiddleFrontal", "ParsOpercularis", "ParsTriangularis", "ParsOrbitalis",
                "LateralOrbitofrontal", "MedialOrbitofrontal", "Precentral", "Paracentral", "FrontalPole"),
    "Parietal": ("SuperiorParietal", "InferiorParietal", "Supramarginal", "Postcentral", "Precuneus"),
    "Temporal": ("SuperiorTemporal", "MiddleTemporal", "InferiorTemporal", "Bankssts", "TransverseTemporal", "TemporalPole", "Fusiform",
                 "Entorhinal", "Parahippocampal"),
    "Occipital": ("LateralOccipital", "Lingual", "Cuneus", "Pericalcarine"),
    "Cingulate, insula": ("RostralAnteriorCingulate", "CaudalAnteriorCingulate", "PosteriorCingulate", "IsthmusCingulate", "Insula")}
INNER = {
    "Medial temporal": ("Hippocampus", "Amygdala"),
    "Deep grey": ("Thalamus", "Caudate", "Putamen", "Pallidum", "AccumbensArea", "VentralDC"),
    "Fluid spaces": ("LateralVentricle", "InferiorLateralVentricle", "ThirdVentricle", "FourthVentricle", "Csf", "ChoroidPlexus"),
    "White matter": ("CorticalWM", "CorpusCallosum", "WMHypoIntensities"),
    "Hindbrain": ("Brainstem", "CerebellumCortex", "CerebellumWM"),
    "Totals": ("CorticalGM", "SubcorticalGM", "TotalGM", "SupraTentorial"),
    "Small": ("OpticChiasm", "Vessel")}
SAY = {"Bankssts": "Superior temporal sulcus", "Csf": "Other CSF", "VentralDC": "Ventral diencephalon", "AccumbensArea": "Accumbens",
       "InferiorLateralVentricle": "Temporal horn", "CorticalWM": "Cerebral white matter", "WMHypoIntensities": "White-matter lesions (T1)",
       "CorticalGM": "Cortical grey", "SubcorticalGM": "Subcortical grey", "TotalGM": "All grey", "SupraTentorial": "Cerebrum",
       "CerebellumCortex": "Cerebellar cortex", "CerebellumWM": "Cerebellar white matter", "Vessel": "Vessels",
       "RostralAnteriorCingulate": "Rostral ant. cingulate", "CaudalAnteriorCingulate": "Caudal ant. cingulate"}


NUMBERS = (1.0, 1.0)  # where the two printed values end, as a share of the panel's width; set per panel


def two(value):
    return f"{value:.2f}".replace("0.", ".", 1).replace("-.00", ".00")


def say(region):
    return SAY.get(region, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", region).capitalize())


def region_of(name):
    region = re.sub(r"^(Left|Right)", "", name.split(" ")[0])
    return "CorpusCallosum" if region.startswith("CorpusCallosum") else region


def rows(axis, groups, reads, title, limit, names):
    """One row per region: a dot per code, joined by a line; regions of a group together, best read first."""
    y, ticks, labels = 0.0, [], []
    for group, regions in groups.items():
        kept = sorted((r for r in regions if r in reads), key=lambda r: ORDER.get(r, 0), reverse=True)
        if names:
            axis.text(limit[0], y - 0.05, group, ha="left", va="center", fontsize=8.5, color=INK, fontweight="bold")
        y += 1
        for r in kept:
            e, w = reads[r]
            axis.plot([w, e], [y, y], color="#c9c9c9", lw=1.6, zorder=2, solid_capstyle="round")
            axis.scatter([w], [y], s=58, color=ORANGE, edgecolor="white", linewidth=0.9, zorder=3)  # larger: a ring where the two tie
            axis.scatter([e], [y], s=24, color=BLUE, edgecolor="white", linewidth=0.7, zorder=4)
            for x, v, look in ((NUMBERS[0], w, {"color": SOFT}), (NUMBERS[1], e, {"color": INK, "fontweight": "bold"})):
                axis.text(x, y, two(v), transform=axis.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, **look)
            ticks.append(y)
            labels.append(say(r))
            y += 1
        y += 0.35
    axis.set_yticks(ticks, labels if names else [""] * len(ticks), fontsize=8.5, color=INK)
    axis.set_ylim(y - 0.6, -0.8)
    axis.set_xlim(*limit)
    axis.set_title(title, fontsize=10.5, color=INK, loc="left", pad=8)
    for x, word, look in ((NUMBERS[0], "whole", {"color": SOFT}), (NUMBERS[1], "regional", {"color": INK, "fontweight": "bold"})):
        axis.text(x, -0.15, word, transform=axis.get_yaxis_transform(), ha="right", va="center", fontsize=8, **look)
    axis.set_xlabel("held-out R²", fontsize=8.5, color=SOFT)
    clean(axis)


def clean(axis):
    axis.grid(axis="x", color=RULE, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, labelsize=8.5, labelcolor=INK)
    axis.tick_params(axis="x", labelcolor=SOFT)
    for side in axis.spines.values():
        side.set_visible(False)


def overall(axis, table, title):
    block = table["blocks"]["all"]["M"]
    for i, (code, label, color) in enumerate((("R512", "Regional code (16 regions)", BLUE), ("C512", "Whole-brain code", ORANGE), ("B512", "Box code (pretrained features)", GREY),
                                              ("A512", "Autoencoder, whole brain", GREY), ("U512", "Regional code, untrained", GREY))):
        m = block[code]
        axis.plot([m["lo"], m["hi"]], [i, i], color=color, lw=2, alpha=0.55, solid_capstyle="round")
        axis.scatter([m["point"]], [i], s=60, color=color, edgecolor="white", linewidth=1, zorder=3)
        axis.text(m["hi"] + 0.008, i, f"{m['point']:.3f}".lstrip("0"), va="center", fontsize=9.5, color=INK)
    axis.set_yticks(range(5), [x for x in ("Regional code (16 regions)", "Whole-brain code", "Box code (pretrained features)", "Autoencoder, whole brain", "Regional code, untrained")],
                    fontsize=9.5)
    axis.set_ylim(4.6, -0.6)
    axis.set_xlim(0, 0.44)
    axis.set_title(title, fontsize=10, color=INK, loc="left", pad=6)
    clean(axis)
    axis.tick_params(axis="y", labelsize=9.5)


report = json.loads((HERE / "score.json").read_text())["anatomy"]
label = json.loads((HERE.parent / "stage138" / "measure_names.json").read_text())
codes, per = report["names"], report["tables"]["whole"]["per_measure"]
kinds = {"SV": "inner", "SA": "area", "CV": "volume", "TA": "thickness"}
reads = {k: defaultdict(list) for k in kinds.values()}
for j, c in enumerate(codes):
    reads[kinds[c[-2:]]][region_of(label[c])].append((per["R512"][j], per["C512"][j]))
reads = {k: {r: tuple(np.mean(v, axis=0)) for r, v in d.items()} for k, d in reads.items()}
shown = {r for g in (*CORTEX.values(), *INNER.values()) for r in g}
left_out = sorted({(k, r) for k, d in reads.items() for r in d if r not in shown})
assert left_out == [("area", "HemisphereWM")], left_out
assert all(r in reads["inner"] for g in INNER.values() for r in g) and all(r in reads[k] for k in ("area", "volume", "thickness") for g in CORTEX.values() for r in g)
ORDER = {r: v[0] for r, v in reads["inner"].items()} | {r: np.mean([reads[k][r][0] for k in ("area", "volume", "thickness")]) for g in CORTEX.values() for r in g}

out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "regional_r2.png"
plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
fig = plt.figure(figsize=(16, 13), facecolor="white")
fig.text(0.012, 0.968, "Sixteen regional networks read more brain anatomy than one whole-brain network", fontsize=17, color=INK, fontweight="bold")
fig.text(0.012, 0.944, "How well each code predicts FreeSurfer measures of ADNI scans: R² on 272 held-out people (1 = perfect, 0 = no better than the average). "
         "Same network type and 512 units each; median of three seeds.", fontsize=10.5, color=SOFT)
overall(fig.add_axes([0.150, 0.785, 0.300, 0.115]), report["tables"]["whole"], "Average over the 192 readable measures, with 95% interval")
overall(fig.add_axes([0.660, 0.785, 0.300, 0.115]), report["tables"]["own"], "Own parts only (37): what a measure does not share with the others")
fig.text(0.012, 0.738, "By brain region", fontsize=13, color=INK, fontweight="bold")
fig.text(0.118, 0.7385, "left and right averaged; best read by the regional code first", fontsize=10.5, color=SOFT)
key = fig.add_axes([0.60, 0.733, 0.39, 0.02])
key.set(xlim=(0, 10), ylim=(0, 1))
key.axis("off")
for x, color, size, text in ((0.3, BLUE, 30, "Regional code (all 16 regions together)"), (6.6, ORANGE, 58, "Whole-brain code")):
    key.scatter([x], [0.5], s=size, color=color, edgecolor="white", linewidth=0.9)
    key.text(x + 0.25, 0.5, text, va="center", fontsize=10.5, color=INK)
NUMBERS = (1.10, 1.24)
rows(fig.add_axes([0.118, 0.062, 0.215, 0.632]), INNER, reads["inner"], "Volumes inside the brain", (-0.02, 0.9), True)
NUMBERS = (1.10, 1.41)
for i, k in enumerate(("area", "volume", "thickness")):  # one set of region names for the three
    rows(fig.add_axes([0.500 + 0.166 * i, 0.062, 0.114, 0.632]), CORTEX, reads[k], f"Cortex: {k}", (-0.01, 0.45), i == 0)
fig.text(0.012, 0.016, "These rows hold all 253 measures except the hemispheres' white-matter surface. 61 of them count as not readable from the scans (R² below .10 from the scans' own components). "
         "Single rows have no intervals here, so read the pattern rather than any one row.", fontsize=8.5, color=SOFT)
fig.savefig(out, dpi=170)
with open(out.with_suffix(".csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["code", "measure", "kind", "regional_r2", "whole_brain_r2", "autoencoder_r2", "regional_minus_whole_brain"])
    for j, c in enumerate(codes):
        a, b, e = (per[k][j] for k in ("R512", "C512", "A512"))
        w.writerow([c, label[c], {"SV": "volume inside the brain", "SA": "cortical area", "CV": "cortical volume", "TA": "cortical thickness"}[c[-2:]],
                    *(f"{v:.4f}" for v in (a, b, e, a - b))])
print(out, "and", out.with_suffix(".csv").name)
lo = {k: (min(min(v) for v in d.values()), max(max(v) for v in d.values())) for k, d in reads.items()}
print("range of the rows:", {k: tuple(round(float(x), 3) for x in v) for k, v in lo.items()})
print("rows where the regional code reads more:", {k: f"{sum(v[0] > v[1] for v in d.values())} of {len(d)}" for k, d in reads.items()})
