"""Figures for stages 88 and 89 from their JSON reports (never re-scores); each PNG ships a .csv twin.

    python plot_stage88_89.py OUT_DIR
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
S88, S89 = HERE / "causal" / "stage88", HERE / "causal" / "stage89"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})


def grid(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def stage88(out):
    r = json.loads((S88 / "entropy_alignment.json").read_text())
    rows, res = r["rows"], r["results"]
    cells = ("e500", "e100", "cont", "red", "pca", "harm", "ae500")
    measures = [
        ("Alignment part\n(whole set)", lambda m: m["train"]["whole"]["align"]),
        ("Entropy part\n(code batches)", lambda m: m["train"]["code"]["entropy"]),
        ("Entropy part\n(whole set)", lambda m: m["train"]["whole"]["entropy"]),
        ("Training InfoNCE\n(logged)", lambda m: m["logged"]["global"]),
        ("TwoNN\n(sphere)", lambda m: float(np.mean(m["two_nn"]))),
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    table = []
    for i, (name, get) in enumerate(measures):
        diffs, var, dof = [], 0.0, 0
        for c in cells:
            h = [get(res[k]) for k, v in rows.items() if v["cell"] == c and v["holds"]]
            f = [get(res[k]) for k, v in rows.items() if v["cell"] == c and not v["holds"]]
            diffs += [b - a for a in h for b in f]
            allv = h + f
            var += np.var(allv, ddof=1) * (len(allv) - 1)
            dof += len(allv) - 1
        sd = np.sqrt(var / dof)
        z = np.array(diffs) / sd
        jitter = np.random.default_rng(i).uniform(-0.18, 0.18, len(z))
        ax.scatter(z, i + jitter, s=14, color=BLUE, alpha=0.55, lw=0)
        ax.plot([np.median(z)] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        p = float((np.array(diffs) < 0).mean())
        ax.text(3.15, i, f"failure lower\nin {p:.0%}", va="center", fontsize=8, color=MUTED)
        table += [[name.replace("\n", " "), d, d / sd] for d in diffs]
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(measures)), [m[0] for m in measures])
    ax.invert_yaxis()
    ax.set_xlim(-3, 3)
    ax.set_xlabel("failure − holder, in seed SDs (59 within-cell pairs; bar = median)")
    ax.set_title("Stage 88: no measure separates 8-unit holders from failures,\nexcept a small, consistent "
                 "training-loss gap", loc="left", fontsize=10, color=INK)
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    write_csv(out / "stage88_pairs.csv", ["measure", "failure_minus_holder", "in_seed_sd"], table)

    own = {}
    import pool_check
    o = pool_check.own_parts()
    new = json.loads((HERE / "causal" / "stage76" / "new_seeds.json").read_text())["rows"]
    pts = []
    for k, v in rows.items():
        if v["cell"] not in cells:
            continue
        last = min(new[k]["last"]) if k in new else min(o[k][w]["spectrum"][-1] for w in ("T1", "FLAIR"))
        loss = res[k]["logged"]["global"]
        mates = [res[j]["logged"]["global"] for j, w in rows.items() if w["cell"] == v["cell"]]
        pts.append((k, v["cell"], v["holds"], last, loss - np.mean(mates)))
    for holds, color, label in ((True, BLUE, "holds"), (False, ORANGE, "fails")):
        q = [p for p in pts if p[2] == holds]
        bx.scatter([p[3] for p in q], [p[4] for p in q], s=30, color=color, label=label, lw=1.5, edgecolor="#fcfcfb")
    bx.axvline(0.40, color=MUTED, lw=1, ls="--")
    bx.text(0.41, bx.get_ylim()[0] + 0.005, "hold rule .40", fontsize=8, color=MUTED)
    s8 = [p for p in pts if p[0] == "c8_ae500_s8"][0]
    bx.annotate("ae500 s8: fails,\nlowest loss of ten", (s8[3], s8[4]), (0.12, s8[4] - 0.01), fontsize=8,
                color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    bx.set_xlabel("completeness: own-parts last value (min over views)")
    bx.set_ylabel("training InfoNCE minus its cell's mean")
    bx.set_title("Loss falls as completeness rises (rank r −.55),\nbut not reliably", loc="left", fontsize=10,
                 color=INK)
    bx.legend(frameon=False, loc="upper center")
    grid(bx)
    write_csv(out / "stage88_loss_vs_completeness.csv", ["label", "cell", "holds", "last_value", "loss_minus_cell_mean"],
              pts)
    fig.tight_layout()
    fig.savefig(out / "stage88.png", dpi=160)


def stage89_d(out):
    r = json.loads((S89 / "cross_width.json").read_text())["D"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    rows = []
    for ax, (bank, latents) in zip(axes, (("fixed", 7), ("drawn", 10))):
        d = r[bank]
        widths = sorted(int(w) for w in d["best"])
        for s in (42, 3, 4):
            ys = [d["scores"][f"c{w}_s{s}"] for w in widths]
            ax.scatter(widths, ys, s=16, color=BLUE, alpha=0.35, lw=0)
            rows += [[bank, w, s, y] for w, y in zip(widths, ys)]
        best = [d["best"][str(w)] for w in widths]
        ax.plot(widths, best, color=BLUE, lw=2, marker="o", ms=5, label="best of 3 seeds")
        ax.axvline(latents + 1, color=ORANGE, lw=1.5, ls="--")
        ax.text(latents + 1.15, -0.1, f"|C| + 1 = {latents + 1}", color=INK, fontsize=8)
        ax.axhline(d["threshold"], color=MUTED, lw=1, ls=":")
        ax.text(widths[0], d["threshold"] + 0.02, f"rule threshold → k_D = {d['k_D']} ({d['verdict']})", fontsize=8,
                color=MUTED)
        ax.set_xticks(widths)
        ax.set_xlabel("code width (units)")
        ax.set_title(f"{bank.capitalize()} bank (|C| = {latents})", loc="left", fontsize=10, color=INK)
        grid(ax)
    axes[0].set_ylabel("worst-direction share of the 16-unit codes\npredicted (min over the three)")
    axes[0].legend(frameon=False, loc="center right")
    fig.suptitle("Stage 89 D: fixed bank jumps exactly at |C| + 1, but the 5% rule reads 10; drawn bank never "
                 "plateaus", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "stage89_D.png", dpi=160)
    write_csv(out / "stage89_D.csv", ["bank", "width", "seed", "score"], rows)


def stage79(out):
    sweep = json.loads((S89 / "width_sweep.json").read_text())["runs"]
    rules = json.loads((S89 / "width_rules.json").read_text())
    widths = sorted({r["width"] for r in sweep})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    rows = []
    loss = {w: [r["heldout_loss"] for r in sweep if r["width"] == w] for w in widths}
    own = {w: [np.mean(list(r["own_r2"].values())) for r in sweep if r["width"] == w] for w in widths}
    for w in widths:
        for a, b in zip(loss[w], own[w]):
            rows.append([w, a, b])
    ax = axes[0]
    for w in widths:
        ax.scatter([w] * len(loss[w]), loss[w], s=14, color=BLUE, alpha=0.4, lw=0)
    ax.plot(widths, [np.mean(loss[w]) for w in widths], color=BLUE, lw=2, marker="o", ms=4)
    ax.set_title("Rule 1: held-out loss (elbow 8, fails)", loc="left", fontsize=10, color=INK)
    ax.set_ylabel("held-out InfoNCE")
    ax = axes[1]
    ax.plot(widths, [np.mean(own[w]) for w in widths], color=BLUE, lw=2, marker="o", ms=4)
    ax.set_title("Labelled reference: own-part R² (k_own 14)", loc="left", fontsize=10, color=INK)
    ax.set_ylabel("mean own-part R² (7 factors)")
    ax = axes[2]
    txt = (S89 / "width_rules.log").read_text().splitlines()
    tbl = [l.split() for l in txt if l.strip() and l.split()[0].isdigit() and "|" in l]
    w2 = [int(t[0]) for t in tbl]
    two = [float(t[2]) for t in tbl]
    top = [float(t[-2]) for t in tbl]
    ax.plot(w2, two, color=BLUE, lw=2, marker="o", ms=4, label="TwoNN of the code")
    ax.axhline(8.09, color=MUTED, lw=1, ls=":")
    ax.text(w2[0], 8.2, "TwoNN of the 10 true latents (8.09)", fontsize=8, color=MUTED)
    ax.set_ylabel("TwoNN")
    ax.set_title("Rule 2: TwoNN + own offset → 11 (passes);\nborrowed offset → 9", loc="left", fontsize=10,
                 color=INK)
    for a in axes:
        a.axvline(11, color=ORANGE, lw=1.5, ls="--")
        a.set_xticks(widths)
        a.set_xlabel("code width (units)")
        grid(a)
    fig.suptitle("Stage 79 (drawn bank, target |C| + 1 = 11), scored in stage 89 C; rule 3 (retrieval) reads 8, "
                 "fails", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "stage79.png", dpi=160)
    write_csv(out / "stage79.csv", ["width", "heldout_loss", "own_mean"], rows)
    write_csv(out / "stage79_twonn.csv", ["width", "twonn", "top1"], list(zip(w2, two, top)))


def stage89_charts(out):
    """A-C: each parent's worst-direction 95% rebuild bound by chart width (width_checks.json's bands)."""
    bands = json.loads((S89 / "width_checks.json").read_text())["bands"]
    colours = {"c10": BLUE, "c12": ORANGE, "c14": "#1baf7a", "c16": "#6250d6"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    rows = []
    for ax, bank, latents in ((axes[0], "fixed", 7), (axes[1], "drawn", 10)):
        for name, fam in bands.items():
            if not name.startswith(bank):
                continue
            key = name.split()[1]
            colour = colours[key]
            first = True
            for parent, r in fam["parents"].items():
                units = sorted(int(u) for u in r["bounds"])
                ys = [r["bounds"][str(u)] for u in units]
                ax.plot(units, ys, color=colour, lw=1.5, alpha=0.9 if r["holds"] else 0.45,
                        ls="-" if r["holds"] else "--", label=f"{key[1:]}-unit parents" if first else None)
                first = False
                for u, y in zip(units, ys):
                    held = r["chart_holds"][str(u)]
                    ax.scatter([u], [y], s=30, color=colour if held else "#fcfcfb", edgecolor=colour, lw=1.5, zorder=3)
                    rows.append([bank, key, parent, r["holds"], u, y, held])
        ax.axhline(0.10, color=MUTED, lw=1, ls=":")
        ax.text(ax.get_xlim()[0] if False else (5.05 if bank == "fixed" else 9.02), 0.11, "width rule: bound ≤ .10",
                fontsize=8, color=MUTED)
        ax.axvline(latents, color=MUTED, lw=1)
        ax.text(latents + 0.05, 0.33, f"|C| = {latents}", fontsize=8, color=INK)
        ax.set_xticks(range(5 if bank == "fixed" else 9, (10 if bank == "fixed" else 12)))
        ax.set_xlabel("chart width (units)")
        ax.set_title(f"{bank.capitalize()} bank" + (" (10-unit parents: stage 84 B)" if bank == "fixed" else
                                                     " (no parent holds all seven factors)"),
                     loc="left", fontsize=10, color=INK)
        ax.legend(frameon=False, loc="upper right")
        grid(ax)
    axes[0].set_ylabel("worst-direction rebuild error (95% bound)")
    fig.suptitle("Stage 89 A–C: filled = chart keeps all seven factors, hollow = it loses one; solid line = the "
                 "parent holds, dashed = it fails", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "stage89_charts.png", dpi=160)
    write_csv(out / "stage89_charts.csv", ["bank", "parent_width", "parent", "parent_holds", "chart_units", "bound",
                                           "chart_holds"], rows)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    stage88(out)
    stage89_d(out)
    stage79(out)
    stage89_charts(out)
    print("wrote", *sorted(p.name for p in out.glob("*.png")))
