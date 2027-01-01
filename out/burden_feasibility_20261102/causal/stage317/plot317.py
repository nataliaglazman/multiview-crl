"""Stage 317's picture: what each of the 16 regions' codes reads on its own (score.json's saved reads; nothing is re-scored).

    python plot317.py [SCORE.json OUT.png]      # writes OUT.png and OUT.csv (every readable measure, every region)
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, SOFT, RULE, BRAIN, BLUE = "#191919", "#666666", "#d9d9d9", "#e3e3e3", "#2a78d6"
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
AREAS = {  # brain area -> its FreeSurfer structures, front to back; the rest (totals, white matter, vessels) count in "All" only
    "Frontal": ("SuperiorFrontal", "RostralMiddleFrontal", "CaudalMiddleFrontal", "ParsOpercularis", "ParsTriangularis", "ParsOrbitalis",
                "LateralOrbitofrontal", "MedialOrbitofrontal", "Precentral", "Paracentral", "FrontalPole"),
    "Cingulate,\ninsula": ("RostralAnteriorCingulate", "CaudalAnteriorCingulate", "PosteriorCingulate", "IsthmusCingulate", "Insula"),
    "Deep\ngrey": ("Thalamus", "Caudate", "Putamen", "Pallidum", "AccumbensArea", "VentralDC"),
    "Medial\ntemporal": ("Hippocampus", "Amygdala", "Entorhinal", "Parahippocampal"),
    "Other\ntemporal": ("SuperiorTemporal", "MiddleTemporal", "InferiorTemporal", "Bankssts", "TransverseTemporal", "TemporalPole", "Fusiform"),
    "Parietal": ("SuperiorParietal", "InferiorParietal", "Supramarginal", "Postcentral", "Precuneus"),
    "Occipital": ("LateralOccipital", "Lingual", "Cuneus", "Pericalcarine")}
MIDDLE = {"Fluid\nspaces": ("LateralVentricle", "InferiorLateralVentricle", "ThirdVentricle", "FourthVentricle", "Csf", "ChoroidPlexus"),
          "Hind-\nbrain": ("Brainstem", "CerebellumCortex", "CerebellumWM")}
KIND = {"CV": " volume", "SA": " area", "TA": " thickness", "SV": ""}
SAY = {"Bankssts": "superior temporal sulcus", "Csf": "other CSF", "VentralDC": "ventral diencephalon", "AccumbensArea": "accumbens",
       "InferiorLateralVentricle": "temporal horn", "CorticalWM": "cerebral white matter", "WMHypoIntensities": "white-matter lesions",
       "CorticalGM": "cortical grey", "SubcorticalGM": "subcortical grey", "TotalGM": "all grey matter", "SupraTentorial": "cerebrum",
       "CerebellumCortex": "cerebellar cortex", "CerebellumWM": "cerebellar white matter", "Vessel": "vessels", "Brainstem": "brain stem",
       "HemisphereWM": "hemisphere"}


def two(value):
    return f"{value:.2f}".replace("0.", ".", 1).replace("-.00", ".00")


def parts(code, names):
    """FreeSurfer code -> (side, structure, words)."""
    side, structure = re.match(r"(Left|Right|)(\w+)", names[code]).groups()
    word = SAY.get(structure, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", structure).lower())
    return side, structure, (f"{side.lower()} {word}" if side else word) + KIND[code[-2:]]


def place(centre, box, left_is_low):
    """A region's place in words, from its centre as a share of the brain's box (left-right, back-front, bottom-top)."""
    x, y, z = (centre - box[0]) / (box[1] - box[0])
    x = x if left_is_low else 1 - x
    side = "left" if x < 0.4 else "right" if x > 0.6 else "middle"
    along = "front" if y > 0.63 else "back" if y < 0.35 else ""
    height = "top" if z > 0.6 else "bottom" if z < 0.34 else ""
    return ", ".join(w for w in (side, along, height) if w) if (side, along, height) != ("middle", "", "") else "centre"


def main(source, target):
    score, names = json.loads(Path(source).read_text()), json.loads((HERE.parent / "stage138" / "measure_names.json").read_text())
    whole = score["tables"]["whole"]
    keep, codes = whole["readable"], score["names"]
    what = [parts(codes[j], names) for j in keep]
    alone = np.array([whole["regions"][f"G{i:02d}"] for i in range(16)])[:, keep]
    joined, brain = (np.array(whole["per_measure"][k])[keep] for k in ("R512", "C512"))
    geo = np.load(HERE.parent / "stage305" / "geo16.npz")["GEO16"]
    voxels = np.argwhere(geo >= 0)
    box = voxels.min(0), voxels.max(0)
    centre = np.array([np.argwhere(geo == i).mean(0) for i in range(16)])

    # which side of the map is the left: the lateral regions' codes say it, and must agree
    share = (centre[:, 0] - box[0][0]) / (box[1][0] - box[0][0])
    left, right = (np.array([w[0] == side for w in what]) for side in ("Left", "Right"))
    lead = {i: alone[i, left].mean() - alone[i, right].mean() for i in range(16) if abs(share[i] - 0.5) > 0.15}
    votes = {(share[i] < 0.5) == (d > 0) for i, d in lead.items()}
    print("lateral regions: left minus right,", {f"g{i:02d}": (round(float(share[i]), 2), round(float(d), 3)) for i, d in lead.items()})
    assert len(votes) == 1, "the regions' codes do not agree on which side is the left"
    left_is_low = votes.pop()

    columns = [("All", "", np.ones(len(keep), bool))]
    for area, structures in AREAS.items():
        columns += [(area, side, np.array([w[1] in structures and w[0] == name for w in what])) for side, name in (("L", "Left"), ("R", "Right"))]
    columns += [(area, "", np.array([w[1] in structures for w in what])) for area, structures in MIDDLE.items()]
    columns = [c for c in columns if c[2].any()]
    order = np.argsort(-centre[:, 1])  # front to back
    places = [place(centre[i], box, left_is_low) for i in range(16)]
    assert len(set(places)) == 16, places
    cells = np.array([[alone[i, c[2]].mean() for c in columns] for i in order])
    below = np.array([[row[c[2]].mean() for c in columns] for row in (joined, brain)])

    plt.rcParams.update({"font.family": "Liberation Sans", "text.color": INK})
    top = np.ceil(max(cells.max(), below.max()) * 10) / 10
    size = (15.6, 10.7)
    fig = plt.figure(figsize=size, facecolor="white")
    n, gap = len(columns), 0.35
    axis = fig.add_axes([0.182, 0.075, 0.535, 0.745])
    axis.set_xlim(0, n)
    axis.set_ylim(18 + gap + 0.05, 0)
    axis.axis("off")

    def cell(x, y, value, strong=False):
        shade = max(value, 0) / top
        axis.add_patch(Rectangle((x + 0.03, y + 0.035), 0.94, 0.93, facecolor=RAMP(shade), edgecolor="none"))
        if strong:
            axis.add_patch(Rectangle((x + 0.05, y + 0.055), 0.90, 0.89, facecolor="none", edgecolor=INK, linewidth=1.5))
        axis.text(x + 0.5, y + 0.52, two(value), ha="center", va="center", fontsize=9, color="white" if shade > 0.52 else INK)

    for x in range(n):
        for y in range(16):
            cell(x, y, cells[y, x], strong=y == int(np.argmax(cells[:, x])))
        for y in range(2):
            cell(x, 16 + gap + y, below[y, x])
        area, side, mask = columns[x]
        axis.text(x + 0.5, 18 + gap + 0.33, str(int(mask.sum())), ha="center", va="center", fontsize=8, color=SOFT)
        axis.text(x + 0.5, -0.22, {"L": "left", "R": "right"}.get(side, ""), ha="center", va="bottom", fontsize=8.5, color=SOFT)
        if side != "R":
            axis.text(x + (1 if side else 0.5), -0.75, area, ha="center", va="bottom", fontsize=9.5, linespacing=1.05)
    axis.text(-0.15, 18 + gap + 0.33, "measures", ha="right", va="center", fontsize=8, color=SOFT)

    # each row: where the region is (from the side and from above), its place in words, what it reads best
    outline = {a: (geo >= 0).any(a) for a in (0, 2)}
    frame, height = axis.get_position(), 1 / (18 + gap + 0.05)
    for y, i in enumerate(order):
        middle = frame.y1 - frame.height * (y + 0.5) * height
        for k, a in enumerate((0, 2)):
            tall = 0.033
            small = fig.add_axes([0.012 + 0.037 * k, middle - tall / 2, tall * size[1] / size[0] * 1.15, tall])
            picture = np.where((geo == i).any(a), 2.0, np.where(outline[a], 1.0, np.nan))
            picture = picture.T if a == 0 else picture.T if left_is_low else picture.T[:, ::-1]
            small.imshow(picture, origin="lower", cmap=matplotlib.colors.ListedColormap([BRAIN, BLUE]), vmin=1, vmax=2, interpolation="nearest")
            small.axis("off")
        axis.text(-0.15, y + 0.52, places[i].capitalize(), ha="right", va="center", fontsize=9.5)
        best = np.argsort(-alone[i])[:3]
        words = ", ".join(f"{what[j][2]} {two(alone[i, j])}" for j in best)
        axis.text(n + 0.2, y + 0.52, words[0].upper() + words[1:], ha="left", va="center", fontsize=8.2, color=INK, clip_on=False)
    for y, label in enumerate(("All 16 regions together", "One whole-brain network")):
        axis.text(-0.15, 16 + gap + y + 0.52, label, ha="right", va="center", fontsize=9.5, fontweight="bold")
    axis.text(n + 0.2, -0.22, "The three measures it reads best", ha="left", va="bottom", fontsize=9.5, clip_on=False)
    fig.text(0.0125, frame.y1 + 0.009, "from the side,\nfrom above", fontsize=8, color=SOFT, va="bottom", linespacing=1.05)

    fig.text(0.0125, 0.968, "A region's code mostly reads nearby anatomy best; all 16 together read far more than any one", fontsize=17, fontweight="bold", va="center")
    fig.text(0.0125, 0.938, "Held-out R² on 272 people, averaged over an area's measures (volume, surface, thickness). One region's code is 32 numbers a scan; "
             "all 16 together and the whole-brain network are 512.", fontsize=10.5, color=SOFT, va="center")
    fig.text(0.0125, 0.914, "Outlined: the region that reads an area best. Median of three training seeds, T1 and FLAIR averaged.",
             fontsize=10.5, color=SOFT, va="center")
    bar = fig.add_axes([frame.x0 + frame.width / n * 0.05, 0.034, 0.16, 0.012])
    bar.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=RAMP, extent=(0, top, 0, 1))
    bar.set_yticks([])
    bar.set_xticks([0, top / 2, top], ["0 or less", two(top / 2), two(top)], fontsize=8.5, color=SOFT)
    bar.tick_params(length=0, pad=3)
    for edge in bar.spines.values():
        edge.set_color(RULE)
    fig.savefig(target, dpi=180, facecolor="white")
    with open(Path(target).with_suffix(".csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["measure", *(f"g{i:02d}" for i in range(16)), "all 16 regions together", "one whole-brain network"])
        for j, w in enumerate(what):
            out.writerow([w[2], *(f"{v:.4f}" for v in (*alone[:, j], joined[j], brain[j]))])
    print(target, [c[0].replace("\n", " ") + c[1] for c in columns])


if __name__ == "__main__":
    main(*(sys.argv[1:] or (HERE / "score.json", HERE / "regions_alone.png")))
