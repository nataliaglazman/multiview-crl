"""Plot changes and final leads from aggregate.txt, in percentage points of R²."""

import csv
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


HERE = Path(__file__).resolve().parent
LABELS = {
    "equal measures": "All 253 measures",
    "equal families": "Four groups weighted equally",
    "volumes inside the brain": "Volumes inside the brain",
    "cortical volume": "Cortical volume",
    "cortical area": "Cortical area",
    "cortical thickness": "Cortical thickness",
    "original 84": "Original 84 measures",
    "remaining 169": "Other 169 measures",
}
COLS = ["change for C / change in gap with AE fixed", "average C vs side AE"]


def load():
    rows = {}
    for line in (HERE / "aggregate.txt").read_text().splitlines():
        if not line.startswith(" "):
            key = line.split(",")[0]
        for col in COLS:
            if line.strip().startswith(col + " "):
                values = tuple(100 * float(x) for x in re.findall(r"[+-]\d+\.\d+", line))
                if len(values) != 3 or (key, col) in rows:
                    raise ValueError(line)
                rows[key, col] = values
    if set(rows) != {(k, c) for k in LABELS for c in COLS}:
        raise ValueError("missing or unexpected row")
    return rows


def plot(rows):
    ink, text, grid = "#152f45", "#466074", "#dbe4e9"
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 6.25))
    fig.subplots_adjust(left=0.277, right=0.945, top=0.773, bottom=0.205, wspace=0.24)
    fig.text(
        0.027,
        0.935,
        "Averaging the two whole-brain codes helped most with volumes",
        color=ink,
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.027,
        0.887,
        "ADNI  ·  1 mm scans  ·  512 values per scan  ·  272 people outside encoder training  ·  3 training runs",
        color=text,
        fontsize=11,
    )
    y = [8.4, 7.35, 5.87, 4.82, 3.77, 2.72, 1.24, 0.19]
    labels = ("Gain from averaging", "Final lead over the autoencoder")
    limits = (-2.5, 8.3)
    for i, (ax, col) in enumerate(zip(axes, COLS)):
        color = ["#007667", "#2458a0"][i]
        ax.set_title(labels[i], color=color, fontsize=12.5, weight="bold", pad=12)
        ax.set_xlim(limits)
        ax.set_ylim(-0.44, 9)
        ax.set_xticks([-2, 0, 2, 4, 6, 8])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.0f}" if x else "0"))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=grid, lw=0.6)
        ax.axvline(0, lw=1.1, color="#7895a8")
        for cut in (6.61, 1.98):
            ax.axhline(cut, color=grid, lw=0.8)
        ax.axhspan(7.91, 8.94, facecolor=color, alpha=0.055)
        ax.tick_params(length=0, colors=text, pad=5, labelsize=10)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        for j, (key, pos) in enumerate(zip(LABELS, y)):
            val, low, high = rows[key, col]
            ax.plot([low, high], [pos, pos], lw=2.1, color=color, solid_capstyle="round")
            ax.scatter(
                val, pos, s=63 if not j else 42, edgecolor="white", linewidth=0.85, color=color, zorder=3
            )
            weight = "bold" if j == 0 else "normal"
            if not i:
                ax.text(
                    0.027,
                    pos,
                    LABELS[key],
                    transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData),
                    color=ink,
                    fontsize=11,
                    weight=weight,
                    va="center",
                )
            ax.text(
                1.02,
                pos,
                f"{val:+.2f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                color=ink,
                fontsize=10.5,
                weight=weight,
            )
    fig.text(
        0.027,
        0.102,
        "Percentage points of variation explained. Lines show paired 95% intervals from 1,000 resamples of people and runs.",
        color=ink,
        fontsize=10.5,
    )
    fig.text(
        0.027,
        0.058,
        "T1 and FLAIR were scaled separately, then averaged for contrastive. The autoencoder performed best with both codes side by side.",
        color=text,
        fontsize=9.8,
    )
    fig.savefig(HERE / "gain.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    data = load()
    with (HERE / "gain.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["measures", "comparison", "estimate_pp", "low_pp", "high_pp"])
        for k, name in LABELS.items():
            for c, label in zip(COLS, ("gain", "final lead")):
                writer.writerow([name, label, *[f"{v:.3f}" for v in data[k, c]]])
    plot(data)
