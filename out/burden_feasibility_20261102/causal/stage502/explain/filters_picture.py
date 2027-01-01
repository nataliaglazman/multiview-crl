"""A picture that explains the fine-detail filters (asked by Natalia, 1 Jan 2027). A drawn brain, no participant.
The steps are those of random418.py and local418.py in 2D: filter, sign dropped, averaged nearby (2.5 voxels), every second voxel."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import correlate, distance_transform_edt, gaussian_filter, gaussian_laplace

HERE = Path(__file__).resolve().parent
SURFACE, INK, SOFT, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
SIGNED = LinearSegmentedColormap.from_list("signed", ["#a32a2a", "#e34948", "#f0efec", "#2a78d6", "#0d366b"])
AMOUNT = LinearSegmentedColormap.from_list("amount", ["#fcfcfb", "#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"])
NEAR, SPACING, UP = 2.5, ((1, None), (2, .7), (3, 1.4)), 5


def drawn_brain():
    """A made-up slice at 2 mm: folded grey matter, white matter, fluid, a few spots. The same anatomy as T1 and as FLAIR."""
    rng, mm = np.random.default_rng(4), 2 / UP
    h, w = 96 * UP, 80 * UP
    y, x = np.mgrid[:h, :w] * mm
    y, x = y - h * mm / 2, x - w * mm / 2
    inside = (np.abs(x) / 68) ** 2.2 + (np.abs(y) / 84) ** 2.1 < 1
    fluid = ~inside
    for a in np.arange(0, 2 * np.pi, 2 * np.pi / 30):
        a = a + rng.normal(0, .05)
        edge = np.array([68 * np.cos(a), 84 * np.sin(a)])
        way = -edge / np.linalg.norm(edge)
        side, bend, long = np.array([-way[1], way[0]]), rng.normal(0, .016), rng.uniform(11, 27)
        for s in np.arange(-2, long, .3):
            c = edge + way * s + side * bend * s ** 2
            fluid |= (x - c[0]) ** 2 + (y - c[1]) ** 2 < 1.1 ** 2
    fluid |= (np.abs(x) < 1.0) & (np.abs(y) > 42)
    grey = (distance_transform_edt(~fluid) * mm < 3.6) & inside & ~fluid
    oval = lambda cx, cy, a, b, t: (((x - cx) * np.cos(t) + (y - cy) * np.sin(t)) / a) ** 2 + ((-(x - cx) * np.sin(t) + (y - cy) * np.cos(t)) / b) ** 2 < 1
    deep = np.zeros_like(inside)
    hole = np.zeros_like(inside)
    for s in (-1, 1):
        deep |= oval(s * 13, 12, 7, 11, s * .35) | oval(s * 27, -4, 5, 15, -s * .25)
        hole |= oval(s * 7, -17, 4, 15, s * .28) | oval(s * 16, 32, 4, 13, -s * .35)
    spots = oval(-23, -27, 3.2, 3.2, 0) | oval(25, 31, 3.6, 2.8, 0) | oval(-29, 25, 2.8, 3.4, 0) | oval(19, -35, 2.6, 2.6, 0)
    small = lambda v: gaussian_filter(v, 1.0 / mm).reshape(h // UP, UP, w // UP, UP).mean((1, 3))
    out = {}
    for name, (f, g, m, d, p) in {"T1": (.18, .58, 1., .66, .62), "FLAIR": (.10, .84, .56, .72, 1.25)}.items():
        v = np.where(inside, m, 0.)
        v[deep] = d
        v[grey] = g
        v[spots & ~grey] = p
        v[(fluid | hole) & inside] = f
        out[name] = small(v) + np.random.default_rng(len(name)).normal(0, .012, (h // UP, w // UP)) * (small(inside * 1.) > .5)
    cut = np.s_[4:92, 4:76]
    return {k: v[cut] for k, v in out.items()}, (small(inside * 1.) > .5)[cut]


def wide(f, gap):
    k = np.zeros((2 * gap + 1,) * 2)
    k[::gap, ::gap] = f
    return k


def steps(v, mask, f, gap, blur):
    y = correlate(v if blur is None else gaussian_filter(v, blur, mode="constant"), wide(f, gap), mode="constant")
    y = np.where(mask, y, 0)
    near = gaussian_filter(np.abs(y), NEAR, mode="constant") / np.maximum(gaussian_filter(mask * 1., NEAR, mode="constant"), 1e-3)
    return y, np.abs(y), np.where(mask, near, np.nan)[::2, ::2]


def tile(k, n=17):
    """A filter on a field of n voxels, scaled to its largest weight."""
    out = np.zeros((n, n))
    a = (n - k.shape[0]) // 2
    out[a:a + k.shape[0], a:a + k.shape[1]] = k
    return out / np.abs(out).max()


def main():
    scans, mask = drawn_brain()
    flat = np.random.default_rng(1).normal(size=(12, 3, 3))          # the 2D filters of stage 502
    flat -= flat.mean((1, 2), keepdims=True)
    flat /= np.sqrt((flat ** 2).sum((1, 2), keepdims=True))
    pick, (gap, blur) = 2, SPACING[0]
    fig = plt.figure(figsize=(13, 10.2), facecolor=SURFACE)
    fig.text(.035, .962, "How the fine-detail filters work", fontsize=21, weight="bold", color=INK)
    fig.text(.035, .930, "The same three steps for every filter, here with one random filter. A drawn brain, not a participant.", fontsize=13, color=SOFT)
    left, wide_, gap_, tall = (.072, .255, .438, .621, .804), .178, .0, .290
    heads = (("The scan", ""), ("A tiny filter", "a pattern of weights"), ("1. Slide it over", "blue: looks like the pattern\nred: looks like its opposite"),
             ("2. Drop the sign", "only how strongly,\nnot which way round"), ("3. Average nearby", "how much detail is around\neach place (about 5 mm)"))
    for x, (a, b) in zip(left, heads):
        fig.text(x + wide_ / 2, .893, a, fontsize=14.5, weight="bold", color=INK, ha="center", va="top")
        fig.text(x + wide_ / 2, .866, b, fontsize=11.5, color=SOFT, ha="center", va="top", linespacing=1.25)
    for r, name in enumerate(("T1", "FLAIR")):
        y0 = .537 - r * .300
        fig.text(.047, y0 + tall / 2, name, fontsize=17, weight="bold", color=INK, ha="center", va="center", rotation=90)
        got = steps(scans[name], mask, flat[pick], gap, blur)
        top = [np.percentile(np.abs(got[0][mask]), 97), np.percentile(got[1][mask], 97), np.nanpercentile(got[2], 99)]
        show = ((0, np.where(mask, scans[name], np.nan), dict(cmap="gray", vmin=0, vmax=1.1)), (2, np.where(mask, got[0], np.nan), dict(cmap=SIGNED, vmin=-top[0], vmax=top[0])),
                (3, np.where(mask, got[1], np.nan), dict(cmap=AMOUNT, vmin=0, vmax=top[1])), (4, got[2], dict(cmap=AMOUNT, vmin=np.nanpercentile(got[2], 2) * .8, vmax=top[2])))
        for c, v, how in show:
            ax = fig.add_axes([left[c], y0, wide_, tall])
            ax.imshow(v, interpolation="nearest", **how)
            ax.axis("off")
        ax = fig.add_axes([left[1] + .040, y0 + .100, .098, .125])
        ax.imshow(flat[pick], cmap=SIGNED, vmin=-.65, vmax=.65)
        for i in range(3):
            for j in range(3):
                q = flat[pick][i, j]
                ax.text(j, i, f"{q:+.1f}".replace("-", "−"), ha="center", va="center", fontsize=11, color="#ffffff" if abs(q) > .3 else INK)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(MUTED)
        fig.text(left[1] + wide_ / 2, y0 + .090, "same filter\nfor T1 and FLAIR" if r else "3 × 3 voxels here,\n3 × 3 × 3 in our scans", fontsize=10.5, color=SOFT, ha="center", va="top", linespacing=1.25)
    fig.add_artist(plt.Line2D([.035, .975], [.222, .222], color="#e1e0d9", lw=1))
    fig.text(.035, .204, "Which filters?", fontsize=16, weight="bold", color=INK, va="top")
    grid = np.arange(-8, 9)
    dot = np.zeros((17, 17))
    dot[8, 8] = 1
    edges = [gaussian_filter(dot, s, order=(0, 1)) for s in (.7, 1.4, 2.8)]
    blobs = [-gaussian_laplace(dot, s) for s in (.7, 1.4, 2.8)]
    cube = np.random.default_rng(1).normal(size=(12, 3, 3, 3))       # the real 3D ones, first draw; the middle slice is shown
    cube -= cube.mean((1, 2, 3), keepdims=True)
    rand = []
    for m in (0, 1, 4, 5, 8, 9):
        g, b = SPACING[m // 4]
        k = tile(wide(cube[m, 1], g))
        rand.append(k if b is None else gaussian_filter(k, b))
    for x0, head, sub, tiles in ((.035, "Chosen by us (your draft)", "edges in any direction and small blobs, three sizes each", edges + blobs),
                                 (.520, "Random (formula, network with built-in alignment)", "weights drawn by chance, three sizes; six of the twelve are shown", rand)):
        fig.text(x0, .168, head, fontsize=13, weight="bold", color=INK, va="top")
        fig.text(x0, .144, sub, fontsize=11.5, color=SOFT, va="top")
        for i, k in enumerate(tiles):
            ax = fig.add_axes([x0 + i * .0755, .030, .068, .0867])
            k = k / np.abs(k).max()
            ax.imshow(k, cmap=SIGNED, vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#c3c2b7")
    fig.savefig(HERE / "fine-detail-filters.png", dpi=130, facecolor=SURFACE)
    a, b = (steps(scans[n], mask, flat[pick], gap, blur) for n in ("T1", "FLAIR"))
    deep = distance_transform_edt(mask) > 4
    print("alike, T1 and FLAIR, away from the rim: signed %.2f, sign dropped %.2f, averaged %.2f" % tuple(np.corrcoef(p, q)[0, 1] for p, q in (
        (a[0][deep], b[0][deep]), (a[1][deep], b[1][deep]), (a[2][deep[::2, ::2]], b[2][deep[::2, ::2]]))))


main()
