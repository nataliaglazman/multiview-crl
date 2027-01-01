"""Plot paired runs from scores.csv. Run in the output folder."""

import csv

import matplotlib.pyplot as plt
import numpy as np

with open("scores.csv") as f:
    table = list(csv.DictReader(f))
runs = sorted({r["seed"] for r in table})
methods = ["ae", "plain", "detail"]
labels = ["Autoencoder", "Contrastive", "Contrastive\n+ local matching"]
colors = ["#64748b", "#2471bc", "#008464"]
fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
fig.subplots_adjust(left=0.08, right=0.98, wspace=0.16, bottom=0.22, top=0.75)
fig.text(0.08, 0.92, "Local matching helped most on the smallest signals", size=17, weight="bold", color="#102339")
fig.text(
    0.08,
    0.855,
    "Each line joins one matched run. The colored bars and numbers give the six-run mean.",
    size=11,
    color="#495e75",
)
for ax, d in zip(axes, ("2", "4", "6")):
    rows = [r for r in table if r["measure"] == d]
    values = np.array(
        [
            [min(float(r["r2"]) for r in rows if r["seed"] == seed and r["method"] == method) for method in methods]
            for seed in runs
        ]
    )
    ax.set_title(f"{d} voxels across", fontsize=12, pad=9, weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e7ecf1")
    ax.spines[:].set_visible(False)
    ax.axhline(0, color="#a8b6c3", lw=0.9)
    ax.plot(values.T, color="#b1bdcb", alpha=0.75, lw=1, zorder=1)
    for j, (m, c) in enumerate(zip(values.mean(0), colors)):
        ax.scatter(np.full(len(runs), j), values[:, j], facecolor="white", edgecolor=c, lw=1.5, s=24, zorder=2)
        ax.hlines(m, j - 0.14, j + 0.14, color=c, lw=3, zorder=3)
        ax.text(
            j + (j - 1) * 0.34,
            m + 0.045,
            f"{m:.3f}".replace("-", "−"),
            ha="center",
            color=c,
            weight="bold",
            size=10,
            bbox=dict(facecolor="white", alpha=0.86, linewidth=0, pad=0.6),
        )
    ax.set_xticks(range(3), labels, fontsize=9)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.06, 1.13)
    ax.tick_params(length=0, pad=5)
axes[0].set_ylabel("Test R² from the weaker scan")
fig.text(
    0.08,
    0.035,
    "Simulated brain crops   /   1,000 held-out people   /   Lower of T1 and FLAIR per run   /   12 numbers per scan",
    color="#495e75",
    size=10,
)
fig.savefig("size.png", dpi=160)
