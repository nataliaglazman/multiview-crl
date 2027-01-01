"""Static scientific figure for the matched comparison and paired regional gains."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#172D41", "#485E6E", "#DBE3E8"
PAIR = [("Autoencoder", "P1t", "Ap", "#146F9B"), ("Contrastive", "R1", "F16", "#AE501F")]
LABELS = {"faint": "Faint", "middle": "Middle", "strong": "Strong", "all": "All 192"}


def plot(data):
    plt.rcParams.update({"font.family": "Lato", "font.size": 12, "text.color": INK, "pdf.fonttype": 42,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "figure.facecolor": "white"})
    fig = plt.figure(figsize=(11.9, 6.35))
    fig.text(.025, .938, "How much own variation can each model predict?", size=21, weight="bold")
    fig.text(.025, .878, "ADNI  •  1 mm scans  •  272 held-out people  •  64 measures per signal group  •  One matched run", color=MUTED)
    handles = [Line2D([], [], ls="", marker="o", ms=8, mec=INK, mew=1.6, mfc=color, label=label)
               for color, label in [("white", "Whole brain"), (INK, "16 regions")]]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.253, .807), frameon=False,
               columnspacing=1.5, handlelength=1, ncol=2, borderaxespad=0)
    fig.text(.025, .806, "Signal", weight="bold", va="center")
    fig.text(.127, .806, "Training", weight="bold", va="center")
    fig.text(.72, .806, "Gain from 16 regions", weight="bold", va="center")
    main = fig.add_axes([.265, .224, .400, .546])
    gains = fig.add_axes([.72, .224, .18, .546])
    spans = list(data.values())
    hi = max(r["gaps"][f"{region}-{whole}"]["hi"] for r in spans for _, whole, region, _ in PAIR)
    left = min(0, min(r["gaps"][f"{region}-{whole}"]["lo"] for r in spans for _, whole, region, _ in PAIR))
    xmax = max(.25, max(max(row["seed42"].values()) for row in spans) + .033)
    for ax in (main, gains):
        ax.set_ylim(-.48, 3.48)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.85)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:.2f}" if val else "0"))
    main.set_xlim(0, xmax)
    main.set_xticks([.05 * i for i in range(1 + int(xmax / .05))])
    main.set_xlabel("Own variation explained (R²)", labelpad=6)
    gains.set_xlim(left - .002, max(.06, hi + .003))
    gains.set_xlabel("Change in R²", labelpad=6)
    gains.axvline(0, color="#8496A3", lw=1)
    for i, (key, label) in enumerate(LABELS.items()):
        row, y = data[key], 3 - i
        yp = lambda value: .224 + .546 * (value + .48) / 3.96
        fig.text(.025, yp(y), label, weight="bold", size=13, va="center")
        if i:
            fig.add_artist(Line2D([.025, .979], [yp(y + .5)] * 2, color=GRID if i < 3 else "#9DAFBB",
                                  lw=.9 if i < 3 else 1.3, transform=fig.transFigure))
        for j, (model, whole, region, col) in enumerate(PAIR):
            h = y + .195 * (1 - j * 2)
            fig.text(.127, yp(h), model, va="center", color=col, weight="bold")
            a, b = [row["seed42"][k] for k in (whole, region)]
            main.plot([a, b], [h, h], color=col, lw=2, solid_capstyle="round")
            for x, fill, direction in [(a, "white", -1), (b, col, 1)]:
                main.plot(x, h, marker="o", mfc=fill, mec=col, mew=1.7, ms=8)
                side = direction if a <= b else -direction
                main.annotate(f"{x:.3f}", (x, h), (side * 9, 0), textcoords="offset points", va="center",
                              ha="left" if side == 1 else "right", color=INK, size=11)
            gap = row["gaps"][f"{region}-{whole}"]
            gains.plot([gap["lo"], gap["hi"]], [h, h], lw=2, color=col, solid_capstyle="round")
            gains.plot(gap["gap"], h, "o", ms=7, color=col)
            fig.text(.975, yp(h), f'{gap["gap"]:+.3f}', weight="bold", color=col, ha="right", va="center")
    fig.text(.025, .071, "Own variation is what remains after removing the five largest shared patterns across 253 brain measures.", color=MUTED, size=11)
    fig.text(.025, .032, "Scores average T1 and FLAIR R². Lines on the right show paired 95% intervals from 1,000 resamples of people.", color=MUTED, size=11)
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / f"own_variation.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads((ROOT / "result.json").read_text())["groups"])
