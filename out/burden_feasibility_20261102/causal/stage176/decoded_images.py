"""Stage 176's decoded scans as greyscale images, drawn from out/maps.npz. Draws only: nothing is re-scored.

    python decoded_images.py [--out DIR]

Each image is the group-mean decoded scan (the mean of D(z) over all main subjects, seed 42) plus k times the decoded
average shift of one variable (the mean over its subjects of D(z + δ) − D(z)). k = ±1 is the shift that was decoded;
other k scale it linearly (the linear and exact maps agree at .95–1.00 at k = 1). These are pictures of an average
difference between people, not any person's counterfactual scan.

Writes, into DIR (default out/figures/decoded):
- decoded_{view}.png: rows are the variables, columns the steps, for the contrastive (C) and autoencoder (A) decoders,
  zoomed on the lateral ventricles (axial and coronal).
- flicker_{variable}_{view}.gif: the C decoder's images stepping through k, full axial and coronal slices.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
VARIABLES = ("age", "sex", "mmse", "nfl", "ptau217")
NAME = {"age": "age", "sex": "sex", "mmse": "MMSE", "nfl": "log NfL", "ptau217": "log p-tau217"}
STEPS = {
    "age": ((-2, "−10 y"), (-1, "−5 y"), (0, "mean"), (1, "+5 y"), (2, "+10 y")),
    "sex": ((-1, "female ×2"), (-0.5, "female"), (0, "mean"), (0.5, "male"), (1, "male ×2")),
    "mmse": ((-2, "+6 pts"), (-1, "+3 pts"), (0, "mean"), (1, "−3 pts"), (2, "−6 pts")),
    "nfl": ((-2, "−2 SD"), (-1, "−1 SD"), (0, "mean"), (1, "+1 SD"), (2, "+2 SD")),
    "ptau217": ((-2, "−2 SD"), (-1, "−1 SD"), (0, "mean"), (1, "+1 SD"), (2, "+2 SD")),
}
AXIAL, CORONAL = 46, 40


def slices(volume):
    return {"axial": volume[:, :, AXIAL], "coronal": volume[:, CORONAL, :]}


def box(brain_slice, frac):
    """Central box of the brain on a slice: frac of its extent on each axis."""
    rows, cols = np.where(brain_slice)
    (r0, r1), (c0, c1) = (rows.min(), rows.max()), (cols.min(), cols.max())
    dr, dc = (r1 - r0) * (1 - frac) / 2, (c1 - c0) * (1 - frac) / 2
    return int(r0 + dr), int(r1 - dr) + 1, int(c0 + dc), int(c1 - dc) + 1


def show(ax, image, brain, low, high):
    ax.imshow(np.where(brain, image, low).T, cmap="gray", vmin=low, vmax=high, origin="lower",
              interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def grid(maps, view, out):
    brain = maps[f"mask_{view}"] > 0
    planes = slices(brain)
    boxes = {"axial": box(planes["axial"], 0.62), "coronal": box(planes["coronal"], 0.62)}
    fig, axes = plt.subplots(len(VARIABLES), 23, figsize=(19.5, 9.6),
                             gridspec_kw={"width_ratios": [1] * 5 + [0.15] + [1] * 5 + [0.5] + [1] * 5 + [0.15]
                                          + [1] * 5})
    fig.subplots_adjust(left=0.07, right=0.995, top=0.86, bottom=0.02, wspace=0.03, hspace=0.12)
    groups = (("C", "axial", 0), ("C", "coronal", 6), ("A", "axial", 12), ("A", "coronal", 18))
    for ax in axes.ravel():
        ax.axis("off")
    for r, x in enumerate(VARIABLES):
        for arm, plane, start in groups:
            base = maps[f"ref_{arm}_{view}"].astype(float)
            shift = maps[f"dec_{arm}_{x}_{view}"].astype(float)
            low, high = np.percentile(base[brain], [1, 99.5])
            r0, r1, c0, c1 = boxes[plane]
            b = slices(brain)[plane][r0:r1, c0:c1]
            for j, (k, label) in enumerate(STEPS[x]):
                ax = axes[r, start + j]
                ax.axis("on")
                show(ax, slices(base + k * shift)[plane][r0:r1, c0:c1], b, low, high)
                ax.set_title(label, fontsize=8, pad=2)
            if r == 0:
                left, right = axes[0, start].get_position().x0, axes[0, start + 4].get_position().x1
                fig.text((left + right) / 2, 0.895, f"{'contrastive' if arm == 'C' else 'autoencoder'} code, {plane} "
                         f"{AXIAL if plane == 'axial' else CORONAL}", ha="center", fontsize=10.5)
        axes[r, 0].set_ylabel(NAME[x], rotation=0, ha="right", va="center", fontsize=10, labelpad=8)
    fig.suptitle(f"Stage 176, {view.upper()}: the decoded scans themselves, stepping along each variable (seed 42)",
                 fontsize=13, x=0.01, ha="left", y=0.99)
    fig.text(0.01, 0.955,
             "Each image: the mean decoded scan of all main subjects plus k × the decoded average shift (mean over "
             "the variable's subjects of D(z + δ) − D(z)). ±1 step is what was decoded; ±2 doubles it linearly. "
             "Covariates as in the stage (age at fixed sex and APOE4; the rest also at fixed age, sex, education).",
             fontsize=8.5, color="0.25", ha="left", va="top", wrap=True)
    fig.text(0.01, 0.925,
             "A picture of an average difference between people, not anyone's counterfactual scan. Zoomed on the "
             "lateral ventricles; one grey scale per decoder and view. Subject's left on the left.",
             fontsize=8.5, color="0.25", ha="left", va="top")
    path = out / f"decoded_{view}.png"
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    return path


def flicker(maps, x, view, out, arm="C"):
    brain = maps[f"mask_{view}"] > 0
    base = maps[f"ref_{arm}_{view}"].astype(float)
    shift = maps[f"dec_{arm}_{x}_{view}"].astype(float)
    low, high = np.percentile(base[brain], [1, 99.5])
    frames = []
    for k, label in STEPS[x] + STEPS[x][-2:0:-1]:
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.01, wspace=0.03)
        for ax, (plane, image) in zip(axes, slices(base + k * shift).items()):
            show(ax, image, slices(brain)[plane], low, high)
        fig.suptitle(f"{NAME[x]}: {label}  ({view.upper()}, {'contrastive' if arm == 'C' else 'autoencoder'} "
                     "decoder, group mean)", fontsize=10)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    path = out / f"flicker_{x}_{view}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=700, loop=0)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maps", type=Path, default=HERE / "out" / "maps.npz")
    parser.add_argument("--out", type=Path, default=HERE / "out" / "figures" / "decoded")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    maps = np.load(args.maps)
    for view in ("t1", "flair"):
        print(grid(maps, view, args.out))
        for x in VARIABLES:
            print(flicker(maps, x, view, args.out))


if __name__ == "__main__":
    main()
