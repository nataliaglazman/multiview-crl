"""Figures from render.py's images.npz and summary.json: one PNG per plane, the three held-out subjects as rows and,
for T1 then FLAIR, the scan's slice (96^2 at 2 mm), the autoencoder's input through the same place when it is coarser than the
scan, and its reconstruction. Each subject's view shares one grey scale (the scan's 1st to 99th percentile inside the
brain); cells with no brain are black.

    python plot.py FOLDER [--prefix ae14]   (writes FOLDER/PREFIX_axial.png, _coronal.png, _sagittal.png)
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def panel(ax, image, mask, low, high):
    shown = np.ma.masked_where(mask, image).T  # first in-plane axis across, second up
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("black")
    ax.imshow(shown, cmap=cmap, vmin=low, vmax=high, origin="lower", interpolation="nearest", extent=(0, 1, 0, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot(folder, prefix="ae14"):
    folder = Path(folder)
    data = np.load(folder / "images.npz")
    summary = json.loads((folder / "summary.json").read_text())
    grid = summary.get("grid", 16)
    full = grid >= data["scan"].shape[-1]
    columns = ("scan", "rebuilt") if full else ("scan", "input", "rebuilt")
    edge = data["scan"].shape[-1]
    titles = {"scan": f"scan ({edge}³)" + (", the input" if full else ""), "input": f"input ({grid}³)", "rebuilt": "rebuilt"}
    views = [v.upper() for v in summary["views"]]
    test = summary["test_r2_inside_brain"]
    paths = []
    for p, plane in enumerate(summary["planes"]):
        width = 11.6 if full else 12.5
        fig, axes = plt.subplots(len(summary["rows"]), 2 * len(columns), figsize=(width, 7.1 if full else 6.9))
        fig.subplots_adjust(left=2.15 / width, right=0.99, top=0.80, bottom=0.02, wspace=0.04, hspace=0.06)
        left = fig.subplotpars.left
        for r, row in enumerate(summary["rows"]):
            for v, view in enumerate(views):
                low, high = data["range"][r, v]
                brain = data["brain"][r, v, p]
                for c, column in enumerate(columns):
                    image = data[column][r, v, p]
                    mask = image == 0 if column == "scan" else brain == 0
                    ax = axes[r, v * len(columns) + c]
                    panel(ax, image, mask, low, high)
                    if r == 0:
                        ax.set_title(f"{view} {titles[column]}", fontsize=9)
            error, r2 = data["error"][r], data["r2"][r]
            name, rank = row.split(" (", 1)
            label = (f"{name}\n{rank.split(' of ')[0]}\n"
                     + "\n".join(f"{view}: error {error[v]:.3f}, R² {r2[v]:.2f}" for v, view in enumerate(views)))
            axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8.5, labelpad=8)
        fig.suptitle(f"ADNI 14-unit autoencoder, {grid}³ input: {plane} middle slice of three held-out subjects "
                     f"(of {summary['subjects_in_test']})", fontsize=12, x=left, ha="left", y=0.99)
        coding = (f"Each {edge}³ scan is coded in 14 values and rebuilt from them." if full
                  else f"Each scan, pooled to {grid}³, is coded in 14 values and rebuilt from them.")
        at16 = summary.get("test_r2_at_16")
        median = (f"Median R² inside the brain, all held-out subjects: T1 {test['t1']['p50']:.2f}, "
                  f"FLAIR {test['flair']['p50']:.2f}"
                  + (f" (averaged to 16³: {at16['t1']['p50']:.2f} / {at16['flair']['p50']:.2f})" if full and at16 else "")
                  + ".")
        fig.text(left, 0.945,
                 "\n".join([coding,
                            "Rows: held-out subjects at the 10th, 50th and 90th percentile of reconstruction error "
                            "(training's loss), averaged over T1 and FLAIR.",
                            median,
                            ("Front to the right, up at the top" if plane == "sagittal" else "Subject's left on the left")
                            + "; cells with no brain black."]),
                 fontsize=8.5, ha="left", va="top", color="0.25")
        path = folder / f"{prefix}_{plane}.png"
        fig.savefig(path, dpi=150, facecolor="white")
        plt.close(fig)
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prefix", default="ae14")
    args = parser.parse_args()
    for path in plot(args.folder, args.prefix):
        print(path)
