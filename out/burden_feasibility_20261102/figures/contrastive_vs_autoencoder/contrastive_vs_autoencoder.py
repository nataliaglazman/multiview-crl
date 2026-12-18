"""FreeSurfer anatomy read from whole-brain ADNI codes by width, on the 272 people the codes never trained on: our 2 mm
contrastive codes (c20, c64, c512) against the autoencoder's (ae20, ae64, ae512), plus stage 251's E512 at 512 units:
InfoNCE on the autoencoder's network, which isolates the network from the loss.
Replaces the supervisor-deck figure built from stage 181 part B, which read all 982 people (710 of them the codes'
training people) under a "held out" label.
Numbers: stage 187 (`causal/stage187/score.json`, whole_heldout and own_heldout: mean R² over the 192 readable whole
measures and the 37 readable own parts, seeds averaged, 95% intervals from resampling people) and stage 251
(`causal/stage251/score.json`, E512 held out). Nothing is recomputed; the points are checked against both stages'
published rules lines, and stage 251's c512 and ae512 against stage 187's.

    python contrastive_vs_autoencoder.py [OUT_DIR]   (writes contrastive_vs_autoencoder.png, .pdf and the .csv twin)
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
INK, MID, FAINT = "#222222", "#6b6b6b", "#eeeeee"
VERM, BLUE = "#D55E00", "#0072B2"  # the earlier deck figure's colours, kept for continuity
WIDTHS = (20, 64, 512)
PANELS = (("whole", "Whole measures (192)"), ("own", "Own parts (37)"))
# stage 187 rules.txt, "held-out subjects alone" lines; stage 251 rules.txt E512 seeds averaged in score.json
PUBLISHED = {"whole": {"c": (0.186, 0.200, 0.182), "ae": (0.180, 0.221, 0.240)},
             "own": {"c": (0.094, 0.132, 0.118), "ae": (0.087, 0.153, 0.185)}}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": MID,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})


def load():
    s187 = json.loads((D / "causal/stage187/score.json").read_text())
    s251 = json.loads((D / "causal/stage251/score.json").read_text())
    assert s187["subjects"]["heldout"] == 272 and s251["anatomy"]["subjects"]["heldout"] == 272
    rows = []
    for key, _ in PANELS:
        m187 = s187[f"{key}_heldout"]["M"]
        m251 = s251["anatomy"][key]["M"]
        for model in ("c", "ae"):
            for width, pub in zip(WIDTHS, PUBLISHED[key][model]):
                p = m187[f"{model}{width}"]
                assert abs(p["point"] - pub) < 0.0006, (key, model, width, p["point"])
                rows.append({"readout": key, "model": {"c": "contrastive", "ae": "autoencoder"}[model],
                             "width": width, "r2": p["point"], "lo": p["lo"], "hi": p["hi"], "stage": 187})
        for arm in ("c512", "ae512"):
            assert abs(m251[arm]["heldout"]["point"] - m187[arm]["point"]) < 1e-6, (key, arm)
        e = m251["E512"]["heldout"]
        rows.append({"readout": key, "model": "contrastive loss, autoencoder's network", "width": 512,
                     "r2": e["point"], "lo": e["lo"], "hi": e["hi"], "stage": 251})
    return rows


def main(out):
    rows = load()
    for r in rows:
        print(f"{r['readout']:5s} {r['model']:40s} {r['width']:4d}  {r['r2']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), dpi=300, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.76, bottom=0.27, wspace=0.12)
    series = (("contrastive", VERM, "Contrastive (our network)", 0.90),
              ("autoencoder", BLUE, "Autoencoder", 1.11))
    for ax, (key, title) in zip(axes, PANELS):
        for model, colour, label, dx in series:
            pts = [r for r in rows if r["readout"] == key and r["model"] == model]
            xs = [r["width"] * dx for r in pts]
            ax.errorbar(xs, [r["r2"] for r in pts], yerr=[[r["r2"] - r["lo"] for r in pts],
                                                          [r["hi"] - r["r2"] for r in pts]],
                        color=colour, marker="o", ms=4, lw=1.3, capsize=2, elinewidth=0.9, label=label, zorder=3)
        e = next(r for r in rows if r["readout"] == key and r["width"] == 512 and r["stage"] == 251)
        ax.errorbar([512], [e["r2"]], yerr=[[e["r2"] - e["lo"]], [e["hi"] - e["r2"]]], color=INK, marker="D", ms=4,
                    mfc="white", mew=1.0, capsize=2, elinewidth=0.9, lw=0, zorder=4,
                    label="Contrastive loss on the\nautoencoder's network")
        ax.set_xscale("log")
        ax.set_xticks(WIDTHS, [str(w) for w in WIDTHS])
        ax.minorticks_off()
        ax.set_xlim(14, 760)
        ax.set_ylim(0, 0.30)
        ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30], ["0", ".05", ".10", ".15", ".20", ".25", ".30"])
        ax.set_xlabel("Code width (units)")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.grid(axis="y", color=FAINT, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Mean FreeSurfer R²")
    axes[0].legend(frameon=False, loc="lower right", fontsize=7, handlelength=1.6, borderaxespad=0.1)
    fig.text(0.02, 0.965, "At 512 units the autoencoder's lead comes from its network, not its loss", fontsize=9.5,
             color=INK, weight="bold", va="top")
    fig.text(0.02, 0.895, "ADNI, read on 272 people the codes never trained on", fontsize=7.5, color=MID, va="top")
    fig.text(0.02, 0.025, "Bars: 95% intervals from resampling people. Our contrastive network narrows to 100 units "
             "before the code,\nso its 512-unit code has at most 100 dimensions. Stages 187 and 251.",
             fontsize=6.3, color=MID, va="bottom")

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"contrastive_vs_autoencoder.{ext}", facecolor="white")
    with open(out / "contrastive_vs_autoencoder.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
