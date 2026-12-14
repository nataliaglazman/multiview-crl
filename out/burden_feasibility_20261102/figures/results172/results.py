"""Stage 172's results in one figure, for an update meeting: the averaged readout (stage 167's B / B80) against the
dense readout (D80), same per-parcel batches, seeds 166-170, synthetic bank (1,000 test subjects).
  a  entries held (of 57) against training steps, every seed, with the pass line (52 incl. burden and ventricle);
  b  which (parcel, factor) entries each arm holds at 80,000 steps, as the number of seeds holding it;
  c  g09's burden: its block's read of burden's own part as a share of the parcel's ceiling, by seed.
Reads stage 167's and 172's score.json; nothing is recomputed.

    python results.py [OUT_DIR]       (writes results.png and results.pdf)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, MID, LIGHT = "#222222", "#7a7a7a", "#d4d4d4"
GREY, ACCENT = "#9a9a9a", "#c2562b"
RAMP = ["#ffffff", "#e4e6ea", "#c3c7cf", "#9aa0ab", "#6b7280", "#3b414c"]  # 0..5 seeds, one neutral hue
FACTORS = ["brain", "thickness", "temporal", "lr", "sulcal", "ventricle", "burden"]
SMALL = 6.5

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "axes.linewidth": 0.6,
                     "axes.edgecolor": MID, "xtick.color": MID, "ytick.color": MID, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.labelcolor": INK})


def load():
    r = json.loads((D / "causal/stage172/score.json").read_text())
    o = json.loads((D / "causal/stage167/score.json").read_text())
    return r, o


def step_a():
    return json.loads((D / "causal/stage151/geometric/step_a.json").read_text())


def share(reads, sa, k):
    c, f = k.split("|")
    return min(reads[k][v] / sa["regions"][c][v]["unique"][f] for v in ("T1", "FLAIR"))


def main(out):
    r, o = load()
    sa = step_a()
    seeds = list(r["arms"]["b80"])
    fig = plt.figure(figsize=(7.4, 2.7), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) entries held against training steps
    ax = fig.add_axes([0.06, 0.17, 0.25, 0.68])
    xs = {20: 0, 40: 1, 80: 2}
    b = {20: [o["arms"]["b"][s]["held_20000_n"] for s in seeds], 40: [r["arms"]["b80"][s]["held_40000_n"] for s in seeds],
         80: [r["arms"]["b80"][s]["held_n"] for s in seeds]}
    d = {40: [r["arms"]["d80"][s]["held_40000_n"] for s in seeds], 80: [r["arms"]["d80"][s]["held_n"] for s in seeds]}
    ax.axhspan(52, 58, color="#f4f4f4", zorder=0)
    ax.axhline(52, color=MID, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(-0.25, 52.8, "pass: 52 of 57,\nburden & ventricle included", fontsize=5.8, color=MID, va="bottom")
    rng = np.random.default_rng(0)
    for data, color, name, off in ((b, GREY, "averaged readout", -0.07), (d, ACCENT, "dense readout", 0.07)):
        steps = sorted(data)
        med = [np.median(data[s]) for s in steps]
        ax.plot([xs[s] + off for s in steps], med, color=color, lw=1.6, zorder=3, label=name)
        for s in steps:
            jit = rng.uniform(-0.04, 0.04, len(data[s]))
            ax.scatter(xs[s] + off + jit, data[s], s=10, color=color, edgecolor="white", lw=0.5, zorder=4)
    ax.text(1.5, 58.2, "57 of 57, every seed", fontsize=5.8, color=ACCENT, ha="center", va="bottom")
    ax.set_xticks([0, 1, 2], ["20k", "40k", "80k"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(15, 61)
    ax.set_yticks([20, 30, 40, 50, 57])
    ax.set_xlabel("training steps")
    ax.set_ylabel("entries held (of 57)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=SMALL, handlelength=1.4)
    fig.text(0.005, 0.95, "a   what each run holds", fontsize=7.6, fontweight="bold", color=INK)

    # (b) which entries each arm holds at 80k: parcels x factors, cells = seeds holding (0-5); blank = not an entry
    parcels = [f"g{i:02d}" for i in range(16)]
    ents = set(r["entries"])
    cmap = ListedColormap(RAMP)
    for j, (arm, name, left) in enumerate((("b80", "averaged readout", 0.385), ("d80", "dense readout", 0.565))):
        ax = fig.add_axes([left, 0.17, 0.16, 0.68])
        grid = np.full((len(FACTORS), 16), np.nan)
        for fi, f in enumerate(FACTORS):
            for pi, c in enumerate(parcels):
                k = f"{c}|{f}"
                if k in ents:
                    grid[fi, pi] = sum(bool(r["arms"][arm][s]["held"][k]) for s in seeds)
        ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-0.5, vmax=5.5, aspect="auto", interpolation="nearest")
        for fi in range(len(FACTORS)):
            for pi in range(16):
                if np.isnan(grid[fi, pi]):
                    ax.add_patch(Rectangle((pi - 0.5, fi - 0.5), 1, 1, facecolor="#f7f7f7", edgecolor="white", lw=0.6))
                else:
                    ax.add_patch(Rectangle((pi - 0.5, fi - 0.5), 1, 1, fill=False, edgecolor="white", lw=0.6))
                    if grid[fi, pi] == 0:
                        ax.text(pi, fi, "×", ha="center", va="center", fontsize=7, color=ACCENT, fontweight="bold")
        ax.set_xticks([0, 9, 15], ["g00", "g09", "g15"])
        ax.set_yticks(range(len(FACTORS)), FACTORS if j == 0 else [""] * len(FACTORS))
        ax.tick_params(length=0, labelsize=SMALL)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(name, fontsize=7, color=GREY if arm == "b80" else ACCENT, pad=3)
        ax.set_xlabel("parcel", fontsize=SMALL)
    cax = fig.add_axes([0.385, 0.03, 0.16, 0.03])
    for i, c in enumerate(RAMP):
        cax.add_patch(Rectangle((i, 0), 1, 1, facecolor=c, edgecolor=LIGHT, lw=0.4))
    cax.set_xlim(0, 6)
    cax.set_ylim(0, 1)
    cax.set_axis_off()
    for i in range(6):
        cax.text(i + 0.5, -0.25, str(i), ha="center", va="top", fontsize=5.8, color=MID)
    fig.text(0.555, 0.045, "seeds of 5 holding the entry (80k steps)", fontsize=5.8, color=MID, va="center")
    fig.text(0.375, 0.95, "b   which parcel holds which factor", fontsize=7.6, fontweight="bold", color=INK)

    # (c) g09's burden, by seed
    ax = fig.add_axes([0.80, 0.17, 0.19, 0.68])
    for arm, color, x in (("b80", GREY, 0), ("d80", ACCENT, 1)):
        vals = [share(r["arms"][arm][s]["reads"]["trained"], sa, "g09|burden") for s in seeds]
        ax.scatter(x + np.linspace(-0.12, 0.12, len(vals)), vals, s=14, color=color, edgecolor="white", lw=0.5,
                   zorder=3)
    ax.axhline(0.70, color=MID, lw=0.6, ls=(0, (3, 2)))
    ax.text(1.42, 0.71, "held", fontsize=5.8, color=MID, va="bottom", ha="right")
    ax.set_xticks([0, 1], ["averaged", "dense"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.05, 1.0)
    ax.set_ylabel("g09 reads burden's own part\n(share of what g09's image shows)", fontsize=SMALL)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.765, 0.95, "c   the lesion in g09", fontsize=7.6, fontweight="bold", color=INK)

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"results.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.04)
    print(f"wrote {out / 'results.png'} and .pdf")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
