"""Stage 311's figures (PC; reads the aggregates only: score.json and maps.npz).

  python figure311.py OUT_DIR [--directions 2]

maps_{C1,A1}.png: for the top directions of each model's own fine detail, where in the brain it follows brightness and
where it follows fine detail (the spread of brightness inside a 2 mm block), T1 and FLAIR.
ends_{C1,A1}.png: at each map's strongest spot, the average 1 mm scan of the fifth of people highest on the direction,
of the lowest fifth, and the difference. Colours and layout as in stage 287's figures.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, RED, GREY = "#257de0", "#ec4647", "#efefef"  # the dataviz palette's diverging pair and neutral midpoint
INK, MUTED = "#1f1f1f", "#6b6b6b"
VIEWS = ("T1", "FLAIR")
R_SHOWN, FADE, VMAX, ALPHA = 0.1, 0.06, 0.3, 0.85  # |r| = .1 is about four times chance over 1,552 people
MODEL = {"C1": "contrastive", "A1": "autoencoder"}
MAP_WORD = {"brightness": "brightness", "detail": "fine detail"}


def num(x, d=2, sign=True):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("0.", ".", 1).replace("-", "−")


def mni(t):
    return "(" + ", ".join(f"{int(round(x))}".replace("-", "−") for x in t) + ")"


def map_cmap():
    stops = [(-0.3, "#0b3d7a"), (-0.1, BLUE), (-0.05, "#9fc4ef"), (0.0, GREY), (0.05, "#f2a3a4"), (0.1, RED),
             (0.3, "#8c1112")]
    return LinearSegmentedColormap.from_list("div311", [((v + VMAX) / (2 * VMAX), c) for v, c in stops])


def crop_box(mask):
    ext = [np.where(mask.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    return [slice(max(int(e[0]) - 2, 0), min(int(e[-1]) + 3, mask.shape[i])) for i, e in enumerate(ext)]


def plane(vol, box, axis, idx):
    sl = list(box)
    sl[axis] = idx
    return vol[tuple(sl)].T  # sagittal and coronal: rows z; axial: rows y (shown with origin lower)


def overlay(r, cmap):
    rr = np.nan_to_num(r)
    c = cmap((np.clip(rr, -VMAX, VMAX) + VMAX) / (2 * VMAX))
    c[..., 3] = np.where(np.isfinite(r), ALPHA * np.clip((np.abs(rr) - FADE) / (R_SHOWN - FADE), 0, 1), 0)
    return c


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def map_panel(ax, under, lims, vol, box, axis, idx, peak, cmap):
    lo, hi = lims
    ax.imshow(plane(under, box, axis, idx), cmap="gray", origin="lower", vmin=lo - 0.15 * (hi - lo),
              vmax=hi + 0.25 * (hi - lo), interpolation="bilinear")
    r = plane(vol, box, axis, idx)
    ax.imshow(overlay(r, cmap), origin="lower", interpolation="nearest")
    rr = np.nan_to_num(np.abs(r))
    if (rr >= R_SHOWN).any() and min(rr.shape) > 1:
        ax.contour(rr, levels=[R_SHOWN], colors="#333333", linewidths=0.7)
    ax.plot(*peak, marker="o", ms=20, mfc="none", mec="white", mew=2.0)
    ax.plot(*peak, marker="o", ms=20, mfc="none", mec=INK, mew=0.9)
    bare(ax)


def pool(vol):
    """A 1 mm volume to its 2 mm blocks, for the maps' background."""
    v = vol.reshape(vol.shape[0] // 2, 2, vol.shape[1] // 2, 2, vol.shape[2] // 2, 2)
    return v.mean((1, 3, 5))


def maps_figure(sc, mp, arm, n_dir, path):
    mask = mp["mask"].astype(bool)
    box = crop_box(mask)
    nx, ny, nz = (b.stop - b.start for b in box)
    widths = [ny / nz, nx / nz, nx / ny]
    under = {v: np.where(mask, pool(mp[f"average_{v}"].astype(np.float32)), np.nan) for v in VIEWS}
    lims = {v: tuple(np.nanpercentile(under[v], [1, 99])) for v in VIEWS}
    rows = [(v, d) for v in VIEWS for d in range(n_dir)]
    h = 1.9 + 2.75 * len(rows)
    fig = plt.figure(figsize=(16, h))
    gs = fig.add_gridspec(len(rows), 7, width_ratios=widths + [0.16] + widths, hspace=0.42, wspace=0.03, left=0.01,
                          right=0.925, top=1 - 2.2 / h, bottom=0.15 / h)
    cmap = map_cmap()
    for i, (view, d) in enumerate(rows):
        name = f"{arm}_{view}_d{d + 1}"
        info = sc["directions"][name]
        for m, kind in enumerate(("brightness", "detail")):
            vol = np.where(mask, mp[f"{name}_{kind}"].astype(np.float32), np.nan)
            (x, y, z), where, r = sc["maps"][name][kind]["peaks"][0]
            axes = [fig.add_subplot(gs[i, 4 * m + c]) for c in range(3)]
            args = (under[view], lims[view], vol, box)
            map_panel(axes[0], *args, 0, x, (y - box[1].start, z - box[2].start), cmap)
            map_panel(axes[1], *args, 1, y, (x - box[0].start, z - box[2].start), cmap)
            map_panel(axes[2], *args, 2, z, (x - box[0].start, y - box[1].start), cmap)
            pos = axes[0].get_position()
            fig.text(pos.x0, pos.y1 + 0.36 / h, f"{view}, direction {d + 1}: {MAP_WORD[kind]}", fontsize=12.5, color=INK,
                     fontweight="bold", va="bottom")
            fig.text(pos.x0, pos.y1 + 0.1 / h, f"{num(100 * info['share_of_part'], 0, False)}% of the part; strongest r "
                     f"{num(r)} at MNI {mni(where)}, new people alone {num(sc['maps'][name][kind]['at_peak_new'])}",
                     fontsize=10.5, color=MUTED, va="bottom")
    fig.text(0.01, 1 - 0.18 / h, f"Where the fine detail that only the {MODEL[arm]} model keeps shows in the scans",
             fontsize=16, color=INK, fontweight="bold", va="top")
    fig.text(0.01, 1 - 0.62 / h, "Left: the correlation (r) of each direction with the brightness of each 2 mm block. "
             "Right: its correlation with fine detail, the spread of brightness inside the block, which only a 1 mm scan "
             "shows.\nAcross all 1,552 people, on the average scan. Blue: lower where the direction is higher; red: "
             f"higher. The outline marks |r| ≥ {num(R_SHOWN, 1, False)} (about four times chance). The ring marks the "
             "strongest block; the slices pass\nthrough it: side view (front of the head on the right), front view and "
             "top view (left hemisphere on the left).", fontsize=10.5, color=MUTED, va="top", linespacing=1.5)
    cax = fig.add_axes([0.945, 0.3, 0.011, 0.35])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-VMAX, VMAX)), cax=cax, extend="both",
                      ticks=[-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
    cb.ax.set_yticklabels(["−.3", "−.2", "−.1", "0", ".1", ".2", ".3"])
    cb.ax.tick_params(colors=MUTED, labelsize=9)
    cb.outline.set_visible(False)
    cb.ax.set_title("r", color=MUTED, fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def ends_figure(sc, mp, arm, n_dir, path, kind="detail"):
    rows = [(v, d) for v in VIEWS for d in range(n_dir)]
    h = 1.3 + 2.5 * len(rows)
    fig = plt.figure(figsize=(16, h))
    gs = fig.add_gridspec(len(rows), 7, width_ratios=[1, 1, 1, 0.12, 1, 1, 1], hspace=0.3, wspace=0.04, left=0.01,
                          right=0.925, top=1 - 1.75 / h, bottom=0.12 / h)
    cmap = map_cmap()
    biggest = 0
    for v, d in rows:
        name = f"{arm}_{v}_d{d + 1}"
        diff = mp[f"{name}_{kind}_high"].astype(np.float32) - mp[f"{name}_{kind}_low"].astype(np.float32)
        biggest = max(biggest, float(np.percentile(np.abs(diff), 99.5)))
    for i, (view, d) in enumerate(rows):
        name = f"{arm}_{view}_d{d + 1}"
        high = mp[f"{name}_{kind}_high"].astype(np.float32)
        low = mp[f"{name}_{kind}_low"].astype(np.float32)
        (block, where, _), corner = sc["maps"][name][kind]["peaks"][0], sc["maps"][name][kind]["crop_corner"]
        at = [2 * b + 1 - c for b, c in zip(block, corner)]
        lo, hi = np.percentile(np.concatenate([high.ravel(), low.ravel()]), [2, 99.5])
        for m, axis in enumerate((2, 1)):  # top view, then front view
            for c, (img, word) in enumerate(((high, "highest fifth"), (low, "lowest fifth"), (high - low, "difference"))):
                ax = fig.add_subplot(gs[i, 4 * m + c])
                p = np.take(img, at[axis], axis).T
                if c < 2:
                    ax.imshow(p, cmap="gray", origin="lower", vmin=lo, vmax=hi, interpolation="nearest")
                else:
                    ax.imshow(p, cmap=cmap, origin="lower", vmin=-biggest, vmax=biggest, interpolation="nearest")
                others = [a for a in range(3) if a != axis]
                ax.plot(at[others[0]], at[others[1]], marker="+", ms=11, mec="#ffd23f" if c < 2 else INK, mew=1.3)
                bare(ax)
                if i == 0:
                    ax.set_title(f"{word} ({'top view' if axis == 2 else 'front view'})", fontsize=10.5, color=MUTED)
                if c == 0 and m == 0:
                    pos = ax.get_position()
                    fig.text(pos.x0, pos.y1 + (0.34 if i == 0 else 0.08) / h, f"{view}, direction {d + 1}, at MNI "
                             f"{mni(where)}", fontsize=12, color=INK, fontweight="bold", va="bottom")
    n = sc["maps"][f"{arm}_T1_d1"]["group"]
    fig.text(0.01, 1 - 0.18 / h, f"The average 1 mm scan at each end of the {MODEL[arm]} model's own fine detail",
             fontsize=16, color=INK, fontweight="bold", va="top")
    fig.text(0.01, 1 - 0.62 / h, f"Boxes of 64 mm around the strongest fine-detail block (cross). About {n[0]} people in each "
             f"group. Brightness is z-scored inside each brain; the difference runs from −{num(biggest, 2, False)} (blue, "
             f"darker in the highest fifth) to +{num(biggest, 2, False)} (red).", fontsize=10.5, color=MUTED, va="top")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--directions", type=int, default=2)
    a = p.parse_args()
    out = Path(a.out_dir)
    sc = json.loads((out / "score.json").read_text())
    with np.load(out / "maps.npz", allow_pickle=False) as d:
        mp = {k: d[k] for k in d.files}
    for arm in MODEL:
        maps_figure(sc, mp, arm, a.directions, out / f"maps_{arm}.png")
        ends_figure(sc, mp, arm, a.directions, out / f"ends_{arm}.png")
        print(f"maps_{arm}.png and ends_{arm}.png")
    maps_figure(sc, mp, "C1", 1, out / "maps_C1_first.png")


if __name__ == "__main__":
    main()
