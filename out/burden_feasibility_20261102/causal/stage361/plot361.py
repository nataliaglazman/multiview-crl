"""Stage 361's picture, from score.json (nothing is re-scored).   python plot361.py [OUT.png]     writes OUT.png and OUT.csv

Left: how often a right region is named where the answer is known, stage 320's rule against the group rule. Right: the regions named for
p-tau217, on the public MNI template (no person's scan) and as a table.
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
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / s) for s in ("stage322", "stage320", "stage317", "stage200", "stage156")), str(HERE.parents[1])]
import groups361 as Q  # noqa: E402
import render_parcels as RP  # noqa: E402

TEMPLATE = Path.home() / ".cache/templateflow/tpl-MNI152NLin2009cAsym"
INK, SOFT, RULE, NOW, GROUP, PALE = "#191919", "#666666", "#d9d9d9", "#a3a3a0", "#257de0", "#9ec5f4"
ROWS = ((("measures", 4), "plain R", "156 brain measures"), (("measures 16%", 8), "sensitive R", "The same measures,\nmade as faint as p-tau217"),
        (("lobes 16%", 8), "sensitive R", "Whole lobes,\njust as faint"), (("lobes 8%", 8), "sensitive R", "Whole lobes,\nat half that strength"))
SLICES = (-34, -14, 8)


def main(out=HERE / "groups_adni.png"):
    sc = json.loads((HERE / "score.json").read_text())
    quality, marker = Q.verdicts(sc)["quality"], sc["markers"][Q.MARKER]
    named = {"T1": marker["T1"]["sensitive"]["group"], "FLAIR": marker["FLAIR"]["sensitive"]["group"], "T1, site and scanner\nadjusted for too": marker["scanner"]["sensitive"]["group"]}
    always = set.intersection(*(set(marker[k][t]["group"]) for k in ("T1", "FLAIR", "scanner") for t in Q.TESTS))
    table = [["what", "rule", "outcomes", "right region named", "%", "of the regions named, right %"]]

    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "text.color": INK})
    fig = plt.figure(figsize=(13.2, 6.5), facecolor="white")
    fig.text(0.02, 0.945, "On ADNI the group rule finds the right region more often, and points p-tau217 to both temporal lobes", fontsize=16, fontweight="bold", va="center")
    fig.text(0.02, 0.895, "Trained regional codes, three trainings. Age, sex and APOE4 are adjusted for. 701 people for the known places, 831 for p-tau217.", fontsize=10.5, color=SOFT, va="center")

    # how often a right region is named
    fig.text(0.02, 0.815, "Where the answer is known: a right region is named in", fontsize=12.5, fontweight="bold", va="center")
    ax = fig.add_axes([0.165, 0.175, 0.24, 0.565])
    for y, (key, version, words) in enumerate(ROWS):
        for dy, rule, colour in ((-0.19, "current", NOW), (0.19, version, GROUP)):
            q = quality[key][rule]
            v = 100 * q["finds"] / q["outcomes"]
            ax.barh(y + dy, v, height=0.34, color=colour, linewidth=0)
            ax.text(v + 1.5, y + dy, f"{v:.0f}%", va="center", fontsize=11, color=INK)
            ax.text(133, y + dy, f"{100 * q['regions right']:.0f}%", ha="right", va="center", fontsize=11, color=SOFT)
            table.append([words.replace("\n", " "), "stage 320's rule" if rule == "current" else "group rule", q["outcomes"], q["finds"], round(v, 1), round(100 * q["regions right"], 1)])
        ax.text(-3, y, words, ha="right", va="center", fontsize=10.5, linespacing=1.2)
    ax.set_xlim(0, 105)
    ax.set_ylim(len(ROWS) - 0.45, -0.55)
    ax.axis("off")
    ax.plot([0, 0], [-0.45, len(ROWS) - 0.55], color=RULE, lw=1)
    ax.text(133, -0.62, "of the regions\nnamed, right", ha="right", va="bottom", fontsize=9.5, color=SOFT, linespacing=1.1)
    for x, colour, words in ((0.165, NOW, "rule used until now"), (0.302, GROUP, "group rule")):
        fig.patches.append(Rectangle((x, 0.768), 0.011, 0.02, transform=fig.transFigure, facecolor=colour, linewidth=0))
        fig.text(x + 0.016, 0.778, words, fontsize=10, color=SOFT, va="center")

    # the template, and the regions named for p-tau217
    tissue = {}
    for name in ("GM", "WM", "CSF"):
        image = nib.as_closest_canonical(nib.load(TEMPLATE / f"tpl-MNI152NLin2009cAsym_res-01_label-{name}_probseg.nii.gz"))
        first = (RP.ORIGIN - image.affine[:3, 3]).round().astype(int)
        tissue[name] = np.asarray(image.dataobj, np.float32)[tuple(slice(a, a + n) for a, n in zip(first, RP.GRID))]
    brain, light = sum(tissue.values()) > 0.5, 0.62 * tissue["GM"] + tissue["WM"] + 0.25 * tissue["CSF"]
    regions = np.where(brain, RP.to_1mm(np.load(HERE.parent / "stage305" / "geo16.npz")["GEO16"]), -1)
    fig.text(0.51, 0.815, "p-tau217 in blood: the regions named", fontsize=12.5, fontweight="bold", va="center")
    rgb = lambda c: np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)]) / 255  # noqa: E731
    fill = np.array([rgb(GROUP) if g in always else rgb(PALE) if g in named["T1"] else (0.93, 0.93, 0.93) for g in range(16)] + [(0.93, 0.93, 0.93)])
    for col, z in enumerate(SLICES):
        ax = fig.add_axes([0.505 + 0.162 * col, 0.40, 0.158, 0.385])
        cut, shade, inside = (RP.take(a, 2, int(z - RP.ORIGIN[2])) for a in (regions, light, brain))
        picture = np.ones((*cut.shape, 3))
        picture[inside] = (fill[cut] * (0.55 + 0.45 * np.clip(shade, 0, 1))[..., None])[inside]
        ax.imshow(picture, interpolation="bilinear")
        for g in range(16):
            here = cut == g
            if here.sum() >= 60:
                ax.contour(here, [0.5], colors="white", linewidths=1.0)
            if g in named["T1"] and here.sum() > 400:
                at = np.argwhere(here).mean(0)
                ax.text(at[1], at[0], f"g{g:02d}", ha="center", va="center", fontsize=10, color=INK, path_effects=[patheffects.withStroke(linewidth=2.6, foreground="white")])
        ax.set_xlim(12, 169)
        ax.set_ylim(206, 12)
        ax.axis("off")
        if col == 0:
            for x, side in ((0.02, "L"), (0.98, "R")):
                ax.text(x, 0.95, side, transform=ax.transAxes, fontsize=10.5, color=SOFT, ha="center")
        ax.text(0.5, -0.03, f"{z:+d} mm".replace("-", "\u2212"), transform=ax.transAxes, fontsize=9, color=SOFT, ha="center", va="top")

    ax = fig.add_axes([0.63, 0.155, 0.36, 0.185])
    ax.set_xlim(0, 16)
    ax.set_ylim(3, -0.75)
    ax.axis("off")
    for r in range(16):
        ax.text(r + 0.5, -0.32, f"g{r:02d}", ha="center", va="center", fontsize=8.5, color=INK if r in named["T1"] else SOFT, fontweight="bold" if r in named["T1"] else "normal")
    for y, (words, group) in enumerate(named.items()):
        ax.text(-0.3, y + 0.5, words, ha="right", va="center", fontsize=9.5, linespacing=1.05)
        for r in range(16):
            ax.add_patch(Rectangle((r + 0.06, y + 0.09), 0.88, 0.82, facecolor=GROUP if r in group and r in always else PALE if r in group else "#f1f1ef", linewidth=0))
            table.append([f"p-tau217, {words}".replace("\n", " "), "group rule", f"g{r:02d}", int(r in group), "", ""])
    for x, colour, words in ((0.63, GROUP, "named in all six versions we ran"), (0.81, PALE, "named, but not in all six")):
        fig.patches.append(Rectangle((x, 0.107), 0.011, 0.02, transform=fig.transFigure, facecolor=colour, linewidth=0))
        fig.text(x + 0.015, 0.117, words, fontsize=9.5, color=SOFT, va="center")
    fig.text(0.02, 0.117, "Named: at most 4 regions in the first row, at most 8 in the others.", fontsize=9.5, color=SOFT, va="center")
    fig.text(0.02, 0.045, "The rule used until now names no region for p-tau217. A group says that something in these regions goes with p-tau217 that no region outside shows, not that all of them do.\n"
             "With site and scanner adjusted for too, the link stays but 10 regions are left, so the place is not certain.", fontsize=9.5, color=SOFT, va="center", linespacing=1.4)
    fig.savefig(out, dpi=200, facecolor="white")
    with open(Path(out).with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows(table)


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
