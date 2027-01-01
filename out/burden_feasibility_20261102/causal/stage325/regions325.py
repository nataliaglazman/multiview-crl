"""Stage 325's second picture: which of the 16 regions go with tau PET and with NfL? Draws score.json; nothing is re-scored.

    python regions325.py score.json regions.png                        # writes regions.png and regions.csv
    python regions325.py score.json regions_pc.png pcregions.json      # the same with the links that PC keeps (pcregions325.py)

Colour and bar: the share of the biomarker's variation (after age and sex) that goes with one region's 10 numbers, corrected for chance. It
is worked out exactly from the region's saved F test. The brain is the public MNI template (grey and white matter maps), not a person.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.ndimage import binary_erosion  # noqa: E402
from scipy.stats import beta  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage317"), str(HERE.parent / "stage200"), str(HERE.parent / "stage156"), str(HERE.parents[1])]
import render_parcels as RP  # noqa: E402
from plot317 import INK, RAMP, RULE, SOFT  # noqa: E402

TEMPLATE = Path.home() / ".cache/templateflow/tpl-MNI152NLin2009cAsym"
MARKERS, SLICES, TOP = ((4, "Tau PET"), (5, "NfL (blood)")), (-34, -14, 8, 38), 0.12
VERSIONS = (("T1", "T1"), ("FLAIR", "FLAIR"), ("FreeSurfer", "Free-\nSurfer"))
HOLDS = {0: ("right movement and touch cortex", "RightPrecentral RightPostcentral"), 1: ("left upper parietal and touch cortex", "LeftSuperiorParietal LeftPostcentral"),
         2: ("thalamus, ventricles", "LeftThalamus RightThalamus LeftLateralVentricle RightLateralVentricle ThirdVentricle"),
         3: ("left orbitofrontal, front cingulate", "LeftMedialOrbitofrontal LeftLateralOrbitofrontal LeftRostralAnteriorCingulate"),
         4: ("left upper and middle temporal, supramarginal", "LeftSuperiorTemporal LeftMiddleTemporal LeftSupramarginal"),
         5: ("right lower frontal, orbitofrontal", "RightParsTriangularis RightParsOrbitalis RightLateralOrbitofrontal"),
         6: ("right temporal (upper, middle, lower)", "RightSuperiorTemporal RightMiddleTemporal RightInferiorTemporal"), 7: ("left lower frontal, movement cortex", "LeftParsOpercularis LeftPrecentral"),
         8: ("right visual cortex", "RightPericalcarine RightLingual RightLateralOccipital"), 9: ("left hippocampus, amygdala, entorhinal", "LeftHippocampus LeftAmygdala LeftEntorhinal LeftTemporalPole"),
         10: ("right hippocampus, amygdala, entorhinal", "RightHippocampus RightAmygdala RightEntorhinal RightTemporalPole"),
         11: ("right parietal, precuneus", "RightSuperiorParietal RightInferiorParietal RightPrecuneus"), 12: ("left cerebellum, fusiform", "LeftCerebellumCortex LeftCerebellumWM LeftFusiform"),
         13: ("upper frontal, back cingulate (both sides)", "LeftSuperiorFrontal RightSuperiorFrontal LeftPosteriorCingulate RightPosteriorCingulate"),
         14: ("right cerebellum", "RightCerebellumCortex RightCerebellumWM"), 15: ("left occipital, precuneus, lower parietal", "LeftLateralOccipital LeftCuneus LeftPrecuneus LeftInferiorParietal")}


def shares(p, people, k=10, used=5):
    """The share of variance behind an F test's p (k numbers, ``used`` columns adjusted for), less what chance gives."""
    free = people - used
    return 1 - (1 - beta.isf(p, k / 2, (free - k) / 2)) * free / (free - k)


def main(source, target, pc=None):
    report, homes = json.loads(Path(source).read_text()), json.loads((HERE.parent / "stage320" / "homes.json").read_text())
    for g, (_, structures) in HOLDS.items():
        assert all(int(np.argmax(homes["structures"][s]["share"])) == g for s in structures.split()), g
    place = {v: np.median(np.array([n["place"] for n in report["variants"][v]], dtype=float), 0) for v, _ in VERSIONS}
    state = lambda v, m, g: 2 if place[v][m, g, 1] < 0.01 else 1 if place[v][m, g, 1] < 0.05 else 0  # noqa: E731
    say = {"title": "Tau PET and NfL each go with most of the brain; tau PET most of all with the left temporal region", "column": "others\naccounted for", "line": ("still linked, others accounted for", "nearly"), "dot": ("still linked (p < .01)", "nearly (.01 to .05)"),
           "note": "\"Others accounted for\": no combination of the other biomarkers and APOE4 takes the link away.\nShares are good to about 2 to 3 points, so only large differences between regions mean something."}
    if pc:
        nets, place_state = json.loads(Path(pc).read_text()), state
        votes = lambda v, m, g, i: sum(n[str(g)]["pc"][i][m] for n in nets[v].values() if str(g) in n) >= (2 if len(nets[v]) == 3 else 1)  # noqa: E731
        state = lambda v, m, g: 2 if votes(v, m, g, 0) else 1 if votes(v, m, g, 1) else 0  # noqa: E731
        assert all(state(v, m, g) >= place_state(v, m, g) for v, _ in VERSIONS for m, _ in MARKERS for g in range(16) if v != "T1" or place_state(v, m, g) == 2), "PC keeps every link that no set takes away"
        say = {"title": "With the PC algorithm, two regions keep a link to tau PET and three to NfL; a looser cutoff gives seven and nine", "column": "PC keeps\nthe link", "line": ("PC keeps the link (.01)", "only at the looser cutoff (.05)"),
               "dot": ("PC keeps the link (.01)", "only at the looser cutoff (.05)"), "note": "PC on APOE4, six biomarkers, cognition and one region at a time. With all 16 regions in one PC graph, no region\nkeeps its link to either biomarker: the regions are too alike. Shares are good to about 2 to 3 points."}
    share = {m: shares(place["T1"][m, :, 0], report["people"]["all six biomarkers"]) for m, _ in MARKERS}
    linked = {m: place["T1"][m, :, 0] < 0.01 for m, _ in MARKERS}
    year = np.median(np.array([n["place"] for n in report["variants"]["one year"]], dtype=float), 0)

    # the template's tissue on the 1 mm grid the regions are drawn on
    tissue = {}
    for name in ("GM", "WM", "CSF"):
        image = nib.as_closest_canonical(nib.load(TEMPLATE / f"tpl-MNI152NLin2009cAsym_res-01_label-{name}_probseg.nii.gz"))
        first = (RP.ORIGIN - image.affine[:3, 3]).round().astype(int)
        tissue[name] = np.asarray(image.dataobj, np.float32)[tuple(slice(a, a + n) for a, n in zip(first, RP.GRID))]
    brain, light = sum(tissue.values()) > 0.5, 0.62 * tissue["GM"] + 1.0 * tissue["WM"] + 0.25 * tissue["CSF"]
    geo = np.load(HERE.parent / "stage305" / "geo16.npz")["GEO16"]
    regions = np.where(brain, RP.to_1mm(geo), -1)
    sides = {g: np.argwhere(regions == g)[:, 0].mean() + RP.ORIGIN[0] for g in range(16)}
    assert all((sides[g] < 0) == HOLDS[g][0].startswith("left") for g in range(16) if HOLDS[g][0].split()[0] in ("left", "right")), "left and right"

    plt.rcParams.update({"font.family": "Liberation Sans", "text.color": INK})
    fig = plt.figure(figsize=(17.2, 9.9), facecolor="white")
    fig.text(0.0125, 0.962, say["title"], fontsize=17, fontweight="bold", va="center")
    fig.text(0.0125, 0.928, f"{report['people']['all six biomarkers']} people, T1 codes, one region at a time. Blue: how much of the biomarker's variation goes with the region, after age and sex.",
             fontsize=11, color=SOFT, va="center")

    # the brains
    wide, tall = 0.1125, 0.1125 * 17.2 / 9.9 * 194 / 157
    for row, (m, name) in enumerate(MARKERS):
        y0 = 0.545 - 0.405 * row
        fig.text(0.0125, y0 + tall + 0.047, name, fontsize=13.5, fontweight="bold", va="center")
        fig.text(0.095, y0 + tall + 0.046, f"{linked[m].sum()} of 16 regions link by themselves; " + ("PC keeps {}, or {} at the looser cutoff\nIn the {} people measured within one year PC keeps {}, or {} at the looser cutoff".format(*(sum(state("T1", m, g) >= k for g in range(16)) for k in (2, 1)), report["people"]["all six within one year"], *(sum(votes("one year", m, g, i) for g in range(16)) for i in (0, 1))).replace("keeps 0, or 0 at the looser cutoff", "keeps none, at either cutoff") if pc else f"{(year[m, :, 0] < 0.01).sum()} in the {report['people']['all six within one year']} people measured within one year"), linespacing=1.4, fontsize=10, color=SOFT, va="center")
        for col, z in enumerate(SLICES):
            ax = fig.add_axes([0.008 + col * (wide + 0.002), y0, wide, tall])
            cut = RP.take(regions, 2, int(z - RP.ORIGIN[2]))
            shade, inside = RP.take(light, 2, int(z - RP.ORIGIN[2])), RP.take(brain, 2, int(z - RP.ORIGIN[2]))
            picture = np.ones((*cut.shape, 3))
            fill = np.array([RAMP(float(np.clip(share[m][g] / TOP, 0, 1)))[:3] if linked[m][g] else (0.95, 0.95, 0.95) for g in range(16)] + [(0.95, 0.95, 0.95)])
            picture[inside] = (fill[cut] * (0.58 + 0.42 * np.clip(shade, 0, 1))[..., None])[inside]
            ax.imshow(picture, interpolation="bilinear")
            for g in range(16):
                here = cut == g
                if here.sum() < 60:
                    continue
                ax.contour(here, [0.5], colors="white", linewidths=1.1)
                if state("T1", m, g):
                    ax.contour(binary_erosion(here, iterations=2).astype(float), [0.5], colors=INK, linewidths=2.4 if state("T1", m, g) == 2 else 1.5, linestyles="solid" if state("T1", m, g) == 2 else [(0, (3.2, 2.0))])
                if here.sum() > 700:
                    at = np.argwhere(binary_erosion(here, iterations=6) if binary_erosion(here, iterations=6).sum() > 80 else here).mean(0)
                    ax.text(at[1], at[0], f"g{g:02d}", ha="center", va="center", fontsize=8.5, color=INK, path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")])
            ax.axis("off")
            ax.set_xlim(12, 169)
            ax.set_ylim(206, 12)
            fig.text(0.008 + col * (wide + 0.002) + wide / 2, y0 + tall + 0.008, f"{z:+d} mm".replace("-", "−"), fontsize=8.5, color=SOFT, ha="center")
            if col == 0:
                for x, side in ((0.03, "L"), (0.97, "R")):
                    ax.text(x, 0.94, side, transform=ax.transAxes, fontsize=10, color=SOFT, ha="center")

    # the list
    order = np.argsort(-share[4])
    ax = fig.add_axes([0.478, 0.115, 0.514, 0.71])
    ax.set_xlim(0, 100)
    ax.set_ylim(16, 0)
    ax.axis("off")
    bars, marks, length = {4: 39.5, 5: 71.3}, {4: 58.0, 5: 89.8}, 13.0
    ax.text(0, -0.35, "Region and what it holds most of", fontsize=10, color=SOFT, va="bottom")
    for m, name in MARKERS:
        ax.text(bars[m], -1.62, name, fontsize=12.5, fontweight="bold", va="bottom")
        ax.text(bars[m], -0.35, "by itself", fontsize=10, color=SOFT, va="bottom")
        ax.text(marks[m] + 4.3, -1.0, say["column"], fontsize=10, color=SOFT, va="bottom", ha="center", linespacing=1.0)
        for k, (_, words) in enumerate(VERSIONS):
            ax.text(marks[m] + 4.3 * k, -0.2, words, fontsize=8.6, color=SOFT, va="bottom", ha="center", linespacing=0.95)
    rows = [["region", "holds", "biomarker", "share alone (T1)", "p alone (T1)", *(f"largest p, others accounted for ({v})" for v, _ in VERSIONS), *(f"PC keeps it ({v})" for v, _ in VERSIONS if pc)]]
    for y, g in enumerate(order):
        if y:
            ax.plot([0, 99], [y, y], color=RULE, lw=0.6, zorder=0)
        ax.text(0, y + 0.5, f"g{g:02d}", fontsize=10, va="center", fontweight="bold")
        ax.text(4.3, y + 0.5, HOLDS[g][0], fontsize=10, va="center")
        for m, name in MARKERS:
            s = share[m][g]
            ax.add_patch(Rectangle((bars[m], y + 0.24), length * s / TOP, 0.52, facecolor=RAMP(float(s / TOP)) if linked[m][g] else "#ededed", edgecolor="none" if linked[m][g] and s > 0.03 else "#c9c9c9", linewidth=0.6))
            ax.text(bars[m] + length * s / TOP + 0.6, y + 0.52, f"{100 * s:.0f}%", fontsize=9.5, va="center", color=INK if linked[m][g] else SOFT)
            for k, (v, _) in enumerate(VERSIONS):
                found = state(v, m, g)
                if found:
                    ax.plot(marks[m] + 4.3 * k, y + 0.5, "o", ms=9, mfc=INK if found == 2 else "white", mec=INK, mew=1.5)
            rows.append([f"g{g:02d}", HOLDS[g][0], name, round(float(s), 4), float(f"{place['T1'][m, g, 0]:.3g}"), *(float(f"{place[v][m, g, 1]:.3g}") for v, _ in VERSIONS), *(("no", "at .05 only", "yes")[state(v, m, g)] for v, _ in VERSIONS if pc)])

    # keys
    bar = fig.add_axes([0.0165, 0.052, 0.12, 0.013])
    bar.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=RAMP, extent=(0, TOP, 0, 1))
    bar.set_yticks([])
    bar.set_xticks([0, TOP / 3, 2 * TOP / 3, TOP], ["0%", "4%", "8%", "12%"], fontsize=9, color=SOFT)
    bar.tick_params(length=0, pad=3)
    for edge in bar.spines.values():
        edge.set_color(RULE)
    keys = [Line2D([], [], color=INK, lw=2.4, label=say["line"][0]), Line2D([], [], color=INK, lw=1.5, ls=(0, (3.2, 2.0)), label=say["line"][1]), Rectangle((0, 0), 1, 1, facecolor="#ededed", edgecolor="#c9c9c9", label="no link")]
    fig.legend(handles=keys, loc="lower left", bbox_to_anchor=(0.152, 0.034), ncol=3, frameon=False, fontsize=9.5, handlelength=2.3, columnspacing=1.4)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, mfc=INK, mec=INK, label=say["dot"][0]), Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=INK, mew=1.5, label=say["dot"][1])], loc="upper right", bbox_to_anchor=(0.995, 0.108), ncol=2, frameon=False, fontsize=9.5, handletextpad=0.2)
    fig.text(0.478, 0.045, say["note"], fontsize=9.3, color=SOFT, va="center", linespacing=1.35)
    fig.savefig(target, dpi=170, facecolor="white")
    with open(Path(target).with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
