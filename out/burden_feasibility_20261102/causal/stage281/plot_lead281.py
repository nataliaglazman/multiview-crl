"""Stage 281, described: R_stop's lead over ae512 per feature (lead = R_stop − ae512, held-out R²), from features.csv.

Panel A: each feature's lead against ae512's own read (faint dots; blue where the lead's 95% interval is above zero),
with the median lead and its middle half in bins of ae512's read. Panel B: the median lead per family, with the
share of its features R_stop reads higher. Writes lead.png and lead_family.csv (its twin). Never re-scores."""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
BLUE, BLUE_BAND, ORANGE, GREY = "#257de0", "#cce3fd", "#f47230", "#c8c8c8"
INK, INK2, GRID = "#191919", "#666666", "#ececec"
LABELS = {  # (feature, family) -> (label, text offset in data units)
    ("ST9SV", "FreeSurfer whole"): ("fourth ventricle", (0.02, 0.0)),
    ("md_pcr_r", "white matter"): ("posterior corona radiata (diffusion MD)", (0.02, 0.0)),
    ("ST128SV", "FreeSurfer whole"): ("white-matter hypointensities", (0.02, -0.004)),
    ("ST88SV", "FreeSurfer whole"): ("right hippocampus", (0.02, 0.0)),
}
FAMILY_NAMES = {
    "FreeSurfer whole": "FreeSurfer measures",
    "FreeSurfer own parts": "FreeSurfer own parts",
    "white matter": "white matter (WMH, diffusion)",
    "cognition and diagnosis": "cognition and diagnosis",
    "fluids and PET": "blood, spinal fluid, PET",
    "hippocampal subfields": "hippocampal subfields",
    "vascular and person": "vascular and demographic",
    "prognosis": "prognosis (decline, conversion)",
}


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("R_stop", "ae512", "delta", "lo", "hi"):
            r[k] = float(r[k])
    return [r for r in rows if np.isfinite(r["delta"])]


def style(axis, grid_axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(INK2)
    axis.tick_params(colors=INK2, labelsize=11)
    axis.grid(axis=grid_axis, color=GRID, lw=1)
    axis.set_axisbelow(True)


def main(out=HERE / "lead.png"):
    rows = load(HERE / "features.csv")
    a = np.array([r["ae512"] for r in rows])
    d = np.array([r["delta"] for r in rows])
    sig = np.array([r["lo"] > 0 for r in rows])

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.55})
    style(ax, "y")
    style(bx, "x")

    # A: lead against ae512's own read
    ax.axvspan(-0.05, 0.10, color="#f5f5f5", zorder=0)
    ax.text(0.025, -0.085, "ae512 fails\n(R² < .10)", ha="center", fontsize=10.5, color=INK2)
    ax.axhline(0, color=INK2, lw=1.2, zorder=2)
    ax.scatter(a[~sig], d[~sig], s=16, color=GREY, alpha=0.7, lw=0, zorder=3)
    ax.scatter(a[sig], d[sig], s=20, color=BLUE, alpha=0.75, lw=0, zorder=3)
    edges = np.array([-0.05, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.90])
    mid, med, q1, q3 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (a >= lo) & (a < hi)
        if m.sum() >= 5:
            mid.append(np.median(a[m]))
            med.append(np.median(d[m]))
            q1.append(np.quantile(d[m], 0.25))
            q3.append(np.quantile(d[m], 0.75))
    ax.fill_between(mid, q1, q3, color=BLUE_BAND, alpha=0.8, lw=0, zorder=2.5)
    ax.plot(mid, med, color=INK, lw=2.5, zorder=4)
    ax.annotate("typical lead\n(median; shaded: middle half)", (mid[-1], med[-1]), xytext=(0.64, 0.095),
                fontsize=10.5, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    for r in rows:
        hit = LABELS.get((r["name"], r["family"]))
        if hit:
            text, (dx, dy) = hit
            ax.annotate(text, (r["ae512"], r["delta"]), xytext=(r["ae512"] + dx, r["delta"] + dy), fontsize=10.5,
                        color=INK, va="center", zorder=5)
            ax.scatter([r["ae512"]], [r["delta"]], s=40, color=BLUE, edgecolors=INK, lw=0.8, zorder=5)
    ax.set_xlim(-0.05, 0.9)
    ax.set_ylim(-0.1, 0.27)
    ax.set_xlabel("how well the autoencoder (ae512) reads the feature  (held-out R²)", fontsize=12, color=INK)
    ax.set_ylabel("how much better R_stop reads it  (R² points)", fontsize=12, color=INK)
    ax.set_title("R_stop's lead is small where the autoencoder fails,\nand largest on features it already reads",
                 loc="left", fontsize=14, color=INK, pad=12)
    ax.legend(handles=[
        plt.Line2D([], [], ls="", marker="o", ms=7, color=BLUE, label=f"lead clearly above 0 ({sig.sum()} features)"),
        plt.Line2D([], [], ls="", marker="o", ms=7, color=GREY, label=f"not clearly above 0 ({(~sig).sum()})")],
        loc="lower right", frameon=False, fontsize=10.5)

    # B: per family
    table = []
    for fam in {r["family"] for r in rows}:
        dd = np.array([r["delta"] for r in rows if r["family"] == fam])
        table.append({"family": fam, "n": len(dd), "share_above_0": round(float(np.mean(dd > 0)), 4),
                      "median_delta": round(float(np.median(dd)), 4),
                      "interval_above_0": int(sum(r["lo"] > 0 for r in rows if r["family"] == fam)),
                      "interval_below_0": int(sum(r["hi"] < 0 for r in rows if r["family"] == fam))})
    table.sort(key=lambda t: t["median_delta"])
    ys = np.arange(len(table))
    bx.barh(ys, [t["median_delta"] for t in table], height=0.6, color=BLUE, zorder=3)
    for y, t in zip(ys, table):
        bx.text(t["median_delta"] + 0.0012, y, f"+{t['median_delta']:.3f}   higher on {t['share_above_0']:.0%}",
                va="center", fontsize=10.5, color=INK)
    bx.set_yticks(ys, [f"{FAMILY_NAMES.get(t['family'], t['family'])}  ({t['n']})" for t in table], fontsize=11,
                  color=INK)
    bx.tick_params(axis="y", length=0)
    bx.set_xlim(0, 0.062)
    bx.set_xlabel("median lead of R_stop over ae512  (R² points)", fontsize=12, color=INK)
    bx.set_title("By kind of feature (number of features)", loc="left", fontsize=14, color=INK, pad=12)

    fig.text(0.01, 0.01, "Stage 281, described (no rule). One dot per feature (661): the seeds' median, both views "
             "averaged, on people neither model trained on. \"Clearly above 0\": the lead's 95% interval is above 0.",
             fontsize=9.5, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.13)
    fig.savefig(out, dpi=150, facecolor="white")
    with open(out.with_name("lead_family.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(out)


if __name__ == "__main__":
    main(*(pathlib.Path(p) for p in sys.argv[1:]))
