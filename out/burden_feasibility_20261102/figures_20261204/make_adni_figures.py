"""More ADNI figures for 4 Dec: the shared width against the code's width (stages 107-114), FreeSurfer anatomy in the
codes (stage 105) and the directions T1 and FLAIR share (stage 118). Reads only aggregate reports; same style and
outputs as make_figures.py (.png, .svg and a .csv of what is plotted).

    /home/ng24/miniconda3/envs/monai_env/bin/python out/burden_feasibility_20261102/figures_20261204/make_adni_figures.py
"""

import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from make_figures import BLUE, CAUSAL, GREEN, GREY, ORANGE, load, save

SKY = "#56B4E9"


# --- 5: TwoNN against the code's width, synthetic banks (known width) and ADNI ------------------------------------

def fig_width():
    rows = []
    for name, e in load("stage107/bank.json").items():
        bank = {"m8": "main", "w10": "main", "w16": "main", "w24": "main", "w32": "main"}.get(name.split("_")[0], "drawn")
        rows.append({"data": f"synthetic {bank} bank", "true width": 7 if bank == "main" else 10, "units": e["units"],
                     "code": name, "twonn": round(e["matched"]["E3"]["twonn"], 3), "calibrated": "", "low": "", "high": ""})
    adni = dict(load("stage107/adni/r3.json")["codes"])
    for path in ("stage109/twonn_c48.json", "stage109/twonn_c64.json", "stage113/twonn_c96.json",
                 "stage113/twonn_c128.json"):
        adni.update(load(path))
    for line in (CAUSAL / "stage114/logs/twonn_c256.log").read_text().splitlines():
        m = re.match(r"(c256_s\d+): 256 units, TwoNN ([\d.]+)", line.strip())
        if m:
            adni[m.group(1)] = {"units": 256, "twonn": float(m.group(2))}
    for name, e in adni.items():
        rows.append({"data": "ADNI", "true width": "", "units": e["units"], "code": name, "twonn": round(e["twonn"], 3),
                     "calibrated": "", "low": "", "high": ""})
    for line in (CAUSAL / "stage114/summary.txt").read_text().splitlines():
        m = re.match(r"calibrated width at (\d+) units \(raw median [\d.]+\): T = ([\d.]+) \(conditions ([\d., ]+)\)", line)
        if m:
            c = [float(x) for x in m.group(3).split(",")]
            rows.append({"data": "ADNI calibrated", "true width": "", "units": int(m.group(1)), "code": "median of 3",
                         "twonn": "", "calibrated": float(m.group(2)), "low": min(c), "high": max(c)})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    for bank, colour, true in (("main", ORANGE, 7), ("drawn", GREEN, 10)):
        by = defaultdict(list)
        for r in rows:
            if r["data"] == f"synthetic {bank} bank":
                by[r["units"]].append(r["twonn"])
        u = sorted(by)
        ax.scatter([x for x in u for _ in by[x]], [v for x in u for v in by[x]], s=22, color=colour, alpha=0.6)
        ax.plot(u, [np.median(by[x]) for x in u], color=colour, lw=2, label=f"{bank} bank (true width {true})")
        ax.axhline(true, color=colour, lw=1, ls="--")
    ax.set_title("Synthetic banks", loc="left")
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32], ["8", "16", "32"])
    ax.set_xlim(6.5, 40)
    ax.set_xlabel("Code width (units)")
    ax.set_ylabel("Estimated shared width (TwoNN)")
    ax.legend(loc="upper left")
    by = defaultdict(list)
    for r in rows:
        if r["data"] == "ADNI":
            by[r["units"]].append(r["twonn"])
    u = sorted(by)
    bx.scatter([x for x in u for _ in by[x]], [v for x in u for v in by[x]], s=22, color="black", alpha=0.5)
    bx.plot(u, [np.median(by[x]) for x in u], color="black", lw=2, label="raw (median of 3 seeds)")
    cal = sorted((r for r in rows if r["data"] == "ADNI calibrated"), key=lambda r: r["units"])
    x = [r["units"] for r in cal]
    y = np.array([r["calibrated"] for r in cal])
    err = np.array([y - [r["low"] for r in cal], [r["high"] for r in cal] - y])
    bx.errorbar(x, y, yerr=err, color=BLUE, lw=2, marker="s", markersize=7, capsize=4,
                label="calibrated to synthetic codes\nof the same width")
    bx.set_title("ADNI", loc="left")
    bx.set_xscale("log", base=2)
    bx.set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
    bx.set_xlim(13, 300)
    bx.set_ylim(0, 23)
    bx.set_xlabel("Code width (units)")
    bx.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig5_shared_width", rows)


# --- 6: held-out kernel R2 of FreeSurfer anatomy (stage 105, the rules' subjects) ----------------------------------

PICKS = (("adni_codebatch_predict1_c16_20k_s2", 11), ("adni_codebatch_predict1_c20_20k_s42", 14),
         ("adni_codebatch_predict1_c32_20k_s1", 24))
ANCHORS = {"icv": "Head size\n(ICV)", "brain": "Brain\nvolume", "ventricle": "Ventricles", "hippocampus": "Hippocampus",
           "thickness": "Cortical\nthickness", "wmh": "White matter\nlesions"}
REPS = (("trained", "Trained code", BLUE), ("chart", "Its chart", SKY), ("untrained", "Untrained twin", GREY),
        ("image", "Image (64 PCA comps)", ORANGE))


def fig_anatomy():
    r2 = load("stage105/score.json")["r2"]["same_visit"]
    rows = []
    for anchor in ANCHORS:
        for view in ("T1", "FLAIR"):
            for name, width in PICKS:
                for rep, key in (("trained", name), ("chart", f"{name}_u{width}"), ("untrained", f"{name}@untrained")):
                    rows.append({"anchor": anchor, "view": view, "representation": rep, "code": key,
                                 "r2": round(r2[key][view]["kernel"][anchor]["r2"], 4)})
            rows.append({"anchor": anchor, "view": view, "representation": "image", "code": "image",
                         "r2": round(r2["image"][view]["kernel"][anchor]["r2"], 4)})
    fig, ax = plt.subplots(figsize=(13, 5.4))
    width = 0.2
    for i, anchor in enumerate(ANCHORS):
        for j, (rep, label, colour) in enumerate(REPS):
            v = [r["r2"] for r in rows if r["anchor"] == anchor and r["representation"] == rep]
            x = i + (j - 1.5) * width
            ax.bar(x, np.mean(v), width * 0.9, color=colour, label=label if i == 0 else None)
            ax.scatter(x + np.linspace(-0.05, 0.05, len(v)), v, s=12, color="black", zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(ANCHORS)), list(ANCHORS.values()))
    ax.set_ylabel("Held-out $R^2$ (kernel ridge)")
    ax.set_ylim(-0.3, 1.0)
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    save(fig, "fig6_anatomy_in_code", rows)


# --- 7: held-out agreement of the 14 shared directions between T1 and FLAIR (stage 118) ----------------------------

def fig_directions():
    rows = []
    panels = (("refs", "16 and 20 units"), ("c64", "64 units"), ("c256", "256 units"))
    for group, _ in panels:
        for label, kinds in load(f"stage118/{group}/graphs.json")["directions"].items():
            for kind, e in kinds.items():
                for k, (a, n) in enumerate(zip(e["held agreement"], e["null95"]), start=1):
                    rows.append({"group": group, "code": label, "kind": kind, "direction": k, "held_agreement": a,
                                 "null95": n})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, (group, title) in zip(axes, panels):
        sub = [r for r in rows if r["group"] == group]
        null = max(r["null95"] for r in sub)
        ax.axhspan(-0.3, null, color="0.92", zorder=0)
        for label in sorted({r["code"] for r in sub}):
            for kind, colour in (("code", BLUE), ("twin", GREY)):
                pts = sorted((r["direction"], r["held_agreement"]) for r in sub if r["code"] == label and r["kind"] == kind)
                ax.plot(*zip(*pts), color=colour, lw=1.8, marker="o", markersize=4)
        ax.set_title(title, loc="left")
        ax.set_xticks([1, 5, 10, 14])
        ax.set_xlabel("Shared direction (rank)")
        ax.set_ylim(-0.3, 1.05)
    axes[0].set_ylabel("Held-out T1-FLAIR agreement")
    handles = [Line2D([], [], color=BLUE, lw=1.8, marker="o", markersize=4, label="Trained (one line per seed)"),
               Line2D([], [], color=GREY, lw=1.8, marker="o", markersize=4, label="Untrained twin"),
               plt.Rectangle((0, 0), 1, 1, color="0.92", label="chance (95%)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig7_shared_directions", rows)


# --- 8: share of simulated anatomical confounding removed by adjusting for each code (stage 122, task G, rbf) ------

SETS = (("code", "Contrastive\ncode", BLUE, ("16/code", "20/code", "32/code")),
        ("chart", "Its\nchart", SKY, ("16/chart", "20/chart", "32/chart")),
        ("twin", "Untrained\ntwin", GREY, ("16/twin", "20/twin", "32/twin")),
        ("ae", "Auto-\nencoder", "#D55E00", ("ae64/code", "ae16/code")),
        ("ae untrained", "Untrained\nAE", "#CCCCCC", ("ae64/twin", "ae16/twin")),
        ("image", "Image\nPCA", ORANGE, ("image",)))


def fig_confounding():
    effects = load("stage122/out/score.json")["effects"]
    rows = []
    for subset in ("all", "heldout"):
        g = effects[subset]["rbf"]["G"]
        for kind, _, _, sources in SETS:
            for source in sources:
                for view in ("T1", "FLAIR"):
                    rows.append({"subset": subset, "set": kind, "source": source, "view": view,
                                 "removed": round(g[f"{source}/{view}"]["removed"], 4)})
        rows.append({"subset": subset, "set": "anchors", "source": "anchors", "view": "",
                     "removed": round(g["anchors"]["removed"], 4)})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    counts = load("stage122/out/score.json")["describe"]
    for ax, subset, title in zip(axes, ("all", "heldout"), ("All subjects", "Held-out subjects")):
        for i, (kind, label, colour, _) in enumerate(SETS):
            v = [r["removed"] for r in rows if r["subset"] == subset and r["set"] == kind]
            ax.bar(i, np.mean(v), 0.75, color=colour)
            ax.scatter(i + np.linspace(-0.15, 0.15, len(v)), v, s=14, color="black", zorder=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(1, color="0.4", lw=1, ls="--")
        ax.set_xticks(range(len(SETS)), [s[1] for s in SETS], fontsize=12)
        ax.set_title(f"{title} (n = {counts[subset]['n']})", loc="left")
    axes[0].set_ylabel("Share of confounding removed")
    axes[0].text(len(SETS) - 0.6, 1.02, "all of it", ha="right", va="bottom", fontsize=12, color="0.3")
    fig.tight_layout()
    save(fig, "fig8_confounding_removed", rows)


if __name__ == "__main__":
    fig_width()
    fig_anatomy()
    fig_directions()
    fig_confounding()
