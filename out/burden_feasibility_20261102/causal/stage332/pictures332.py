"""Stage 332: example pictures for the notes and the user.   python pictures332.py <folder>

scenes.png    four scenes, each in its two looks, as the networks get them
dimmed.png    one scene with the disc, or the stripes, at every strength
graph.png     the causal graph of the eight factors
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import scenes332 as S

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "text.color": "#222222"})
out = Path(sys.argv[1])


def show(ax, picture):
    ax.imshow(picture, cmap="gray", vmin=0, vmax=1.05, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set(linewidth=.5, color="#999999")


a = S.scenes("example", 0, 0, 6)["pictures"]
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.55), gridspec_kw=dict(wspace=.05, hspace=.05, left=.09, right=.995, top=.93, bottom=.01))
for column, scene in enumerate((0, 2, 4, 5)):
    for row in (0, 1):
        show(axes[row, column], a[scene, row])
    axes[0, column].set_title(f"scene {column + 1}", fontsize=9, pad=4)
for row, name in enumerate(("painted", "ink")):
    axes[row, 0].set_ylabel(name, rotation=0, ha="right", va="center", labelpad=6)
fig.savefig(out / "scenes.png", dpi=220, facecolor="white")

fig, axes = plt.subplots(4, 5, figsize=(7.2, 5.15), gridspec_kw=dict(wspace=.05, hspace=.05, left=.16, right=.995, top=.945, bottom=.005))
for row, (name, look) in enumerate((n, l) for n in S.FAINT for l in (0, 1)):
    for column, s in enumerate(S.STRENGTHS):
        show(axes[row, column], S.scenes("example", 0, 0, 6, {name: s})["pictures"][5, look])
        if row == 0:
            axes[row, column].set_title({1.: "full strength"}.get(s, f"× {s:g}"), fontsize=9, pad=4)
    axes[row, 0].set_ylabel(f"{name} dimmed,\n{S.LOOKS[look]}", rotation=0, ha="right", va="center", labelpad=6)
fig.savefig(out / "dimmed.png", dpi=220, facecolor="white")

fig, ax = plt.subplots(figsize=(4.6, 1.9))
at = {"hill": (0, 1), "sun": (0, 0), "house": (1.25, 1.25), "tree": (1.25, .5), "cloud": (1.25, -.25), "disc": (2.5, 1.25), "stripes": (2.5, -.25), "boat": (2.5, .5)}
for effect, causes in S.CAUSES.items():
    for cause in causes:
        ax.annotate("", at[effect], at[cause], arrowprops=dict(arrowstyle="-|>,head_width=.18,head_length=.4", lw=.8, color="#555555", shrinkA=20, shrinkB=20))
for name, (x, y) in at.items():
    ax.text(x, y, name, ha="center", va="center", fontsize=10, fontweight="bold" if name in S.FAINT else "normal")
ax.set_xlim(-.35, 2.95); ax.set_ylim(-.6, 1.6); ax.axis("off")
fig.savefig(out / "graph.png", dpi=220, facecolor="white", bbox_inches="tight", pad_inches=.05)
