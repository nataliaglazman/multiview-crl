"""Stage 296: a picture of the scans its runs train on (no result).

    python scans296.py            writes scans296.png beside this file

Three training subjects of bank L (stage 283's weak-spot bank), chosen by the spot's latent (column 3 of train_zc):
the subjects nearest -1.5, 0 and +1.5. Each row shows the slice that holds most of the spot: T1 and FLAIR as the
whole-scan runs see them (the region, parcel g09, outlined on FLAIR), a close-up of the spot in FLAIR, the spot
alone (this scan minus the same subject's scan in the main bank, which is the same person without the spot), and
the same close-up with every voxel outside parcel g09 set to zero, which is what the region runs see. The spot's
volume is counted as the voxels FLAIR changes by more than 0.05; its share inside the region is the share of the
summed absolute FLAIR change, over the whole volume. SHARE holds that share over the first 200 training subjects
(mean, least, most), measured 21 Dec 23:03.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
BANK, MAIN = D / "bank_causal_nofield_fixedpos_s283l", D / "bank_causal_nofield_fixedpos"
INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"
NEW, MARK = "#257de0", "#f47230"
PARCELS = np.load(HERE.parent / "stage151" / "parcels.npz")["geometric"]
TARGETS = ((-1.5, "A small spot"), (0.0, "A typical spot"), (1.5, "A large spot"))
PARCEL, HALF, LESION = 9, 8, (27.0, 22.0)
SHARE = (0.47, 0.13, 0.97)
EXTENT = (8.5, 55.5)


def load(folder, key, subject):
    return np.asarray(np.load(folder / f"train_{key}.npy", mmap_mode="r")[subject], dtype=np.float32)


def subjects():
    z = np.load(BANK / "train_zc.npy")[:, 3]
    rows = []
    for target, label in TARGETS:
        i = int(np.argmin(np.abs(z - target)))
        flair, t1 = load(BANK, "flair", i), load(BANK, "t1_04", i)
        alone = flair - load(MAIN, "flair", i)
        rows.append({"label": label, "subject": i, "z": float(z[i]), "flair": flair, "t1": t1, "alone": alone,
                     "voxels": int((np.abs(alone) > 0.05).sum()),
                     "inside": float(np.abs(alone)[PARCELS == PARCEL].sum() / np.abs(alone).sum())})
    return rows


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def whole(ax, image, centre, lo, hi, mask=None):
    ax.imshow(image.T, cmap="gray", origin="lower", vmin=lo, vmax=hi, interpolation="nearest")
    if mask is not None:
        ax.contour(mask.T.astype(float), levels=[0.5], colors=[NEW], linewidths=1.5)
    ax.add_patch(Rectangle((centre[0] - HALF - 0.5, centre[1] - HALF - 0.5), 2 * HALF + 1, 2 * HALF + 1, fill=False,
                           edgecolor=MARK, linewidth=1.3))
    ax.set_xlim(*EXTENT)
    ax.set_ylim(*EXTENT)
    bare(ax)


def close(ax, image, centre, lo, hi, mask=None):
    x, y = int(round(centre[0])), int(round(centre[1]))
    window = (slice(x - HALF, x + HALF + 1), slice(y - HALF, y + HALF + 1))
    shown = image[window] if mask is None else np.where(mask[window], image[window], 0.0)
    ax.imshow(shown.T, cmap="gray", origin="lower", vmin=lo, vmax=hi, interpolation="nearest")
    if mask is not None:
        ax.contour(mask[window].T.astype(float), levels=[0.5], colors=[NEW], linewidths=2.0)
    bare(ax)
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_edgecolor(MARK)
        side.set_linewidth(1.3)


def main():
    rows = subjects()
    changed = np.abs(np.stack([row["alone"] for row in rows])).sum(0)
    grid = np.indices(changed.shape).reshape(3, -1)
    centre = (grid * changed.reshape(-1)).sum(1) / changed.sum()
    k = int(changed.sum((0, 1)).argmax())  # the slice that holds most of the spot
    mask = PARCELS[:, :, k] == PARCEL
    top = max(float(np.abs(row["alone"]).max()) for row in rows)

    fig = plt.figure(figsize=(13.0, 9.6), facecolor=SURFACE)
    fig.text(0.035, 0.958, "The scans the weak-spot runs train on", fontsize=17, color=INK, weight="bold")
    fig.text(0.035, 0.926, "Three of the 2,000 training people, one slice of each 3D scan. Every person has the same "
             "small spot in the same place: bright in FLAIR, dark in T1.", fontsize=10.5, color=INK2)
    fig.text(0.035, 0.903, "Only its size differs from person to person. That size is the weak feature the network "
             "has to pick up.", fontsize=10.5, color=INK2)

    left, width, gap, height = 0.168, 0.150, 0.012, 0.212
    heads = ("T1, whole scan", "FLAIR, whole scan", "Close-up of the box", "The spot alone",
             "Close-up, region only")
    subs = ("", "(blue: the region)", "(FLAIR, as the whole-scan\nruns see it)",
            "(this scan minus the same\nperson without the spot)", "(as the region runs see it:\nzero outside the blue line)")
    for j, (head, sub) in enumerate(zip(heads, subs)):
        x = left + j * (width + gap) + width / 2
        fig.text(x, 0.858, head, fontsize=10.5, color=INK, weight="bold", ha="center")
        if sub:
            fig.text(x, 0.854, sub, fontsize=8.5, color=INK2, ha="center", va="top")
    for i, row in enumerate(rows):
        bottom = 0.590 - i * (height + 0.012)
        fig.text(0.035, bottom + height * 0.62, row["label"], fontsize=11, color=INK, weight="bold")
        fig.text(0.035, bottom + height * 0.50, f"{row['voxels']} voxels", fontsize=10, color=INK2)
        fig.text(0.035, bottom + height * 0.40, f"{100 * row['inside']:.0f}% inside the region", fontsize=10, color=INK2)
        boxes = [(left + j * (width + gap), bottom, width, height) for j in range(5)]
        t1, flair = row["t1"][:, :, k], row["flair"][:, :, k]
        ax = fig.add_axes(boxes[0])
        limits = {"t1": (float(t1.min()), float(t1.max())), "flair": (float(flair.min()), float(flair.max()))}
        whole(ax, t1, centre, *limits["t1"])
        if i == 0:
            ax.annotate("the spot", xy=(centre[0], centre[1] + HALF + 0.5), xytext=(centre[0] + 1, centre[1] + 17),
                        color="white", fontsize=8.5, ha="center",
                        arrowprops=dict(arrowstyle="-", color=MARK, lw=1.0, shrinkA=1, shrinkB=0))
            ax.annotate("the lesion", xy=(LESION[0], LESION[1] - 3.4), xytext=(LESION[0] - 4, LESION[1] - 10.5),
                        color="white", fontsize=8.5, ha="center",
                        arrowprops=dict(arrowstyle="-", color="white", lw=0.9, shrinkA=1, shrinkB=0))
        whole(fig.add_axes(boxes[1]), flair, centre, *limits["flair"], mask)
        close(fig.add_axes(boxes[2]), flair, centre, *limits["flair"])
        close(fig.add_axes(boxes[3]), row["alone"][:, :, k], centre, 0.0, top)
        close(fig.add_axes(boxes[4]), flair, centre, *limits["flair"], mask)

    notes = (
        "Whole-scan runs see columns 1 and 2: the full T1 and FLAIR volumes (64 x 64 x 64 voxels). Region runs see "
        "the same volumes with everything outside the blue outline set to zero.",
        f"The region's border cuts through the spot: on average {100 * SHARE[0]:.0f}% of it lies inside the region "
        f"({100 * SHARE[1]:.0f}% to {100 * SHARE[2]:.0f}%, depending on the person).",
        "Why it is called weak: the spot is easy to see, but its size changes little between people. Its effect on "
        "the image is about half the lesion's, which is the weakest of the other seven features.",
        "In training, each scan is also shifted by up to 2 voxels and rotated by up to 3 degrees.",
    )
    for i, note in enumerate(notes):
        fig.text(0.035, 0.108 - i * 0.024, note, fontsize=9.5, color=INK if i == 1 else INK2,
                 weight="bold" if i == 1 else "normal")
    fig.savefig(HERE / "scans296.png", dpi=150, facecolor=SURFACE)
    for row in rows:
        print(f"{row['label']}: training subject {row['subject']}, z {row['z']:+.2f}, {row['voxels']} voxels, "
              f"{100 * row['inside']:.0f}% inside g09")
    print(f"slice {k}, the spot's centre {centre.round(1)}, largest change {top:.2f}")


if __name__ == "__main__":
    main()
