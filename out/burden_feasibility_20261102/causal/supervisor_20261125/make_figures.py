"""Slide figures and tables for the supervisor meeting (25 Nov 2026). Reads page.json (from extract.py + page_data.py);
never re-scores. Writes PNGs and CSV twins into figures/."""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

P = json.load(open(sys.argv[1]))
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
V = ("T1", "FLAIR")
C8, C24, CB = "#257de0", "#f47230", "#00b894"
GREY, REF, INK, MUTE, RULE = "#a3a9b8", "#3d3d45", "#191919", "#666666", "#dddddd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white"})
FACT = ["brain", "ventricle", "burden", "thickness", "temporal", "left–right", "sulcal"]
f2 = lambda x: "–" if x is None else f"{x:.2f}"


def save(fig, name, rows=None, header=None):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    if rows is not None:
        with open(OUT / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)


def table_png(name, header, rows, title, highlight=(), widths=None, note=None):
    cells = [[str(c) for c in r] for r in rows]
    head = [h.replace(" F1", "\nF1") if len(h) > 12 else h for h in header]
    chars = [max(max(len(l) for l in head[j].split("\n")), max(len(r[j]) for r in cells)) for j in range(len(header))]
    colw = [0.125 * c + 0.35 for c in chars]
    W = sum(colw) + 0.3
    rh, hh, th = 0.44, 0.75, 0.6
    H = th + hh + rh * len(cells) + (0.55 if note else 0.15)
    fig = plt.figure(figsize=(max(W, 7), H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, max(W, 7))
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.text(0.15, th * 0.55, title, fontsize=16, fontweight="bold", va="center", color=INK)
    x0 = [0.15 + sum(colw[:j]) for j in range(len(colw))]
    y = th + hh
    for j, h in enumerate(head):
        xx, ha = (x0[j], "left") if j == 0 else (x0[j] + colw[j] - 0.1, "right")
        ax.text(xx, y - 0.08, h, ha=ha, va="bottom", fontsize=13, fontweight="bold", color=INK, linespacing=1.1)
    ax.plot([0.15, x0[-1] + colw[-1]], [y, y], color=INK, lw=1.4)
    for i, r in enumerate(cells):
        if i in highlight:
            ax.add_patch(plt.Rectangle((0.15, y), x0[-1] + colw[-1] - 0.15, rh, color="#eaf2fc", lw=0))
        for j, c in enumerate(r):
            xx, ha = (x0[j], "left") if j == 0 else (x0[j] + colw[j] - 0.1, "right")
            ax.text(xx, y + rh / 2, c, ha=ha, va="center", fontsize=13, color=INK)
        y += rh
        ax.plot([0.15, x0[-1] + colw[-1]], [y, y], color=RULE, lw=0.8)
    if note:
        ax.text(0.15, y + 0.15, note, fontsize=11, color=MUTE, va="top", wrap=True)
    save(fig, name, rows, header)


# 1. ATE bias ladder (linear AIPW), mean over views and seeds, each view x seed as a dot
a, lin = P["ate"]["linear"], P["ate"]["linear"]
tab = np.mean([a["tabular"][v] for v in V])
arms = [("No adjustment", [a["unadjusted"][v] for v in V], REF),
        ("Tabular covariates only", [a["tabular"][v] for v in V], REF),
        ("+ untrained twin code", [a["floor_c8"][v] for v in V], GREY),
        ("+ 24 units, recipe", sum([a["c24_seeds"][v] for v in V], []), C24),
        ("+ 10 units, code batches", sum([a["cb10_seeds"][v] for v in V], []), CB),
        ("+ 8 units, code batches (best of 5; seed 3)", [a["c8"][v] for v in V], C8),
        ("+ true factors (oracle)", [a["oracle"][v] for v in V], REF)]
fig, ax = plt.subplots(figsize=(11, 5.6))
ys = np.arange(len(arms))[::-1]
rows = []
for y, (lab, vals, col) in zip(ys, arms):
    m = float(np.mean(vals))
    ax.barh(y, abs(m), height=0.58, color=col, alpha=0.9 if col not in (REF, GREY) else 0.75)
    ax.scatter(np.abs(vals), [y] * len(vals), s=22, color=INK, zorder=3, alpha=0.6)
    txt = f"{abs(m) if abs(m) < 0.005 else m:.2f}" + ("" if y >= len(arms) - 2 else f"   ({(1 - abs(m) / tab) * 100:.0f}% removed)")
    ax.text(max(abs(m), max(np.abs(vals))) + 0.02, y, txt, va="center", fontsize=13, color=INK)
    rows.append([lab, f"{m:.3f}", f"{(1 - abs(m) / tab) * 100:.0f}%"])
ax.set_yticks(ys, [r[0] for r in arms])
ax.set_xlim(0, 1.45)
ax.set_xlabel("ATE bias (true effect 1; mean over 10 tasks)")
ax.set_title("Adding the code removes most of the image-driven confounding", loc="left", fontsize=17,
             fontweight="bold")
ax.grid(axis="x", color=RULE, lw=0.8)
ax.set_axisbelow(True)
fig.text(0.01, -0.07, "Cross-fitted AIPW, linear nuisance models; 1,000 test subjects. Dots show T1 and FLAIR by seed. "
         "The 8-unit row is the best of 5 seeds (seed 3); 10- and 24-unit rows average 2 seeds.",
         fontsize=11, color=MUTE)
save(fig, "fig1_ate_bias", rows, ["arm", "bias (mean)", "share of tabular-only bias removed"])

# Table 1: ATE bias per view, linear and RBF
hdr = ["Adjustment", "Linear T1", "Linear FLAIR", "RBF T1", "RBF FLAIR", "Removed (lin., mean)"]
keys = [("No adjustment", "unadjusted"), ("Tabular only", "tabular"), ("+ untrained twin (8u)", "floor_c8"),
        ("+ 24u recipe", "c24"), ("+ 24u backbone avg. pool", "gap24"), ("+ 10u code batches", "cb10"),
        ("+ 8u code batches, best of 5 (seed 3)", "c8"), ("+ true factors", "oracle")]
rows = []
for lab, k in keys:
    L, R = P["ate"]["linear"][k], P["ate"]["rbf"][k]
    rem = "" if k in ("unadjusted", "tabular") else f"{(1 - abs(np.mean([L[v] for v in V])) / tab) * 100:.0f}%"
    rows.append([lab, f2(L["T1"]), f2(L["FLAIR"]), f2(R["T1"]), f2(R["FLAIR"]), rem])
table_png("tab1_ate_bias", hdr, rows, "ATE bias by adjustment set (true ATE = 1)", highlight=(6,),
          note="8u is the best of five seeds (stage 64, seed 3); 10u and 24u average two seeds. Stages 55 and 64.")

# 2. ablations of the 24-unit recipe
ab = P["ablations"]
labs = [("Recipe (seed 42)", "recipe"), ("Recipe (seed 2)", "recipe_s2"), ("Code batches", "code_batches"),
        ("No tails", "no_tails"), ("No residual input", "no_residual"), ("No jitter", "no_jitter"),
        ("No prediction term", "no_prediction")]
fig, ax = plt.subplots(figsize=(10, 4.8))
ys = np.arange(len(labs))[::-1]
rows = []
for y, (lab, k) in zip(ys, labs):
    m = np.mean([ab[k][v] for v in V])
    ax.barh(y, m, height=0.58, color=C24 if k.startswith("recipe") else GREY)
    ax.text(m + 0.006, y, f"{ab[k]['T1']:.2f} / {ab[k]['FLAIR']:.2f}", va="center", fontsize=13)
    rows.append([lab, f2(ab[k]["T1"]), f2(ab[k]["FLAIR"])])
ax.axvline(tab, color=REF, ls="--", lw=1)
ax.text(tab, len(labs) - 0.4, " tabular only", color=REF, fontsize=12, va="bottom", ha="right")
ax.set_yticks(ys, [l for l, _ in labs])
ax.set_xlim(0, 0.65)
ax.set_xlabel("ATE bias, T1 / FLAIR (linear AIPW)")
ax.set_title("The prediction term, jitter and residual input carry the 24-unit code", loc="left", fontsize=16,
             fontweight="bold")
ax.grid(axis="x", color=RULE, lw=0.8)
ax.set_axisbelow(True)
save(fig, "fig2_ate_ablations", rows, ["arm", "bias T1", "bias FLAIR"])

# 3. probe readouts: own part and whole factor, per view
CODES = [("c24", "24 units, recipe", C24), ("cb10", "10 units, code batches", CB),
         ("c8", "8 units, best of 5 (seed 3)", C8)]
for read, title, fname in (("own", "Own part of each factor (its SCM noise) read from the code", "fig3_probe_own_part"),
                           ("raw", "Each factor read from the code", "fig4_probe_whole_factor")):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    rows = []
    for ax, v in zip(axes, V):
        for k, (c, lab, col) in enumerate(CODES):
            p = P["probe"][f"{c}|{v}|{read}"]
            y = np.arange(7)[::-1] + (k - 1) * 0.22
            ax.hlines(y, np.maximum(p["lo"], 0), np.maximum(p["hi"], 0), color=col, lw=2)
            ax.scatter(np.maximum(p["mean"], 0), y, s=70, color=col, edgecolor="white", lw=1.5, zorder=3, label=lab)
            for i in range(7):
                rows.append([v, lab, FACT[i], f2(p["mean"][i]), f2(p["lo"][i]), f2(p["hi"][i]), f2(p["floor"][i])])
        ax.set_yticks(np.arange(7)[::-1], FACT)
        ax.set_xlim(-0.02, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
        ax.set_title(v, loc="left", fontsize=15, fontweight="bold")
        ax.grid(axis="x", color=RULE, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("held-out R² (ridge probe)")
    handles = [Line2D([], [], marker="o", ls="", color=col, markersize=9, label=lab) for _, lab, col in CODES]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99), fontsize=12)
    fig.suptitle(title, x=0.01, ha="left", y=1.07, fontsize=17, fontweight="bold")
    fig.text(0.01, -0.08, "Dots: mean across seeds; lines: seed range (8 units: best of 5, seed 3; others: 2). "
             "8- and 10-unit codes use a fixed lesion site; 24-unit code uses random sites.",
             fontsize=11, color=MUTE)
    save(fig, fname, rows, ["view", "code", "factor", "R2 mean", "R2 min seed", "R2 max seed", "untrained R2"])

# 5. block node with tabular variables
B52, B49, B8 = P["block_tab"]["stage52"]["arms"], P["block_tab"]["stage49"]["arms"], P["block_tab"]["c8"]["arms"]


def mean_by_view(arm_specs):
    return [{metric: (None if all(arm[f"{key} / {v}"][metric] is None for arm, key in arm_specs)
                      else float(np.mean([arm[f"{key} / {v}"][metric] for arm, key in arm_specs
                                          if arm[f"{key} / {v}"][metric] is not None])))
             for metric in ("p", "r", "f1", "tp", "fp", "comps")} for v in V]


arms = [("Anchors only", [{**B52["anchors only"]} for _ in V], REF),
        ("Untrained 8-unit twin", [B8[f"c8 / {v} (untrained)"] for v in V], GREY),
        ("24 units, recipe (2 seeds)", mean_by_view([(B49, "recipe"), (B49, "recipe_s2")]), C24),
        ("10 units, code batches (2 seeds)",
         mean_by_view([(B52, "code_batches"), (B52, "code_batches_s2")]), CB),
        ("8 units, best of 5 (seed 3)", [B8[f"c8 / {v}"] for v in V], C8),
        ("Oracle block", [{**B52["oracle block"]} for _ in V], REF)]
fig, ax = plt.subplots(figsize=(10.5, 5))
ys = np.arange(len(arms))[::-1]
rows = []
for y, (lab, rs, col) in zip(ys, arms):
    f1 = [r["f1"] or 0 for r in rs]
    m = np.mean(f1)
    ax.barh(y, m, height=0.6, color=col, alpha=0.75 if col in (REF, GREY) else 0.92)
    ax.scatter(f1, [y] * 2, s=22, color=INK, zorder=3, alpha=0.6)
    pr = "no block edges" if all(r["p"] is None for r in rs) else f"P {np.mean([r['p'] or 0 for r in rs]):.2f} · R {np.mean([r['r'] for r in rs]):.2f}"
    ax.text(max(m, max(f1)) + 0.015, y, f"{m:.2f}   {pr}", va="center", fontsize=12.5)
    for r, v in zip(rs, V):
        rows.append([lab, v, f2(r["p"]), f2(r["r"]), f2(r["f1"]), r["tp"], r["fp"], f2(r["comps"])])
ax.set_yticks(ys, [a[0] for a in arms])
ax.set_xlim(0, 1.35)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xlabel("F1 of block–tabular edges (PC, Fisher-Z, α .05; 10 tasks, 500 held-out subjects)")
ax.set_title("The block links tabular variables to the factors nobody measured", loc="left", fontsize=17,
             fontweight="bold")
ax.grid(axis="x", color=RULE, lw=0.8)
ax.set_axisbelow(True)
fig.text(0.01, -0.05, "Anchors: brain, ventricle, thickness, temporal. Concealed: burden, left–right, sulcal. "
         "Bars average T1/FLAIR; dots show each view. 8u is the best of five seeds (seed 3); 10u and 24u average "
         "two seeds.", fontsize=11, color=MUTE)
save(fig, "fig5_block_tabular_f1", rows, ["arm", "view", "precision", "recall", "F1", "TP", "FP", "components"])

# 6. recall by concealed factor
R52, R49, R8 = P["block_tab"]["stage52"]["recall"], P["block_tab"]["stage49"]["recall"], P["block_tab"]["c8"]["recall"]
conc = P["block_tab"]["stage52"]["concealed"]


def rec(R, keys):
    return [sum(R[k][f][0] for k in keys) / sum(R[k][f][1] for k in keys) for f in conc]


groups = [("Oracle block", rec(R52, ["oracle block"]), REF),
          ("8 units, best of 5 (seed 3)", rec(R8, [f"c8 / {v}" for v in V]), C8),
          ("10 units, code batches", rec(R52, [f"{s} / {v}" for s in ("code_batches", "code_batches_s2") for v in V]), CB),
          ("24 units, recipe", rec(R49, [f"{s} / {v}" for s in ("recipe", "recipe_s2") for v in V]), C24)]
fig, ax = plt.subplots(figsize=(10.5, 4.8))
x = np.arange(len(conc))
w = 0.18
rows = []
for k, (lab, vals, col) in enumerate(groups):
    xs = x + (k - (len(groups) - 1) / 2) * (w + 0.02)
    ax.bar(xs, vals, width=w, color=col, label=lab, alpha=0.75 if col in (REF, GREY) else 0.95)
    rows += [[lab, f, f"{val:.3f}"] for f, val in zip(conc, vals)]
ax.set_xticks(x, [{"lr": "left–right"}.get(f, f) for f in conc])
ax.set_ylim(0, 1.12)
ax.set_ylabel("recall of block–tabular edges")
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=11)
ax.set_title("The 8-unit block recovers concealed-factor links", loc="left", fontsize=16, fontweight="bold", pad=40)
ax.grid(axis="y", color=RULE, lw=0.8)
ax.set_axisbelow(True)
fig.text(0.01, -0.04, "Pooled over seeds and views. 8u is the best of five seeds (seed 3); 10u and 24u average "
         "two seeds. True edges per view and seed: burden 10, left–right 5, sulcal 9.",
         fontsize=11, color=MUTE)
save(fig, "fig6_block_recall_by_factor", rows, ["arm", "concealed factor", "recall"])

# Table 2: what the block holds
BC = P["block_content"]
hdr = ["Code", "Kept dirs", "Burden", "Left–right", "Sulcal"]
rows = []
for lab, k in (("8u code batches, best of 5 (seed 3)", "c8"), ("10u code batches s42", "cb10"),
               ("10u code batches s2", "cb10_s2"), ("24u recipe s42", "c24")):
    r = BC[k]
    rows.append([lab, f"{r['count']} (twin {r['floor_count']})"] +
                [f"{np.mean([r[v]['block_r2'][j] for v in V]):.2f} / {np.mean([r[v]['full_r2'][j] for v in V]):.2f}"
                 for j in range(3)])
table_png("tab2_block_content", hdr, rows, "Concealed own parts held by the block (R², block / whole code)",
          highlight=(0,), note="Mean of T1 and FLAIR. The 8u row is stage 64's best of five seeds (seed 3). "
                               "Label-free count fitted on 2,000 training subjects.")

# Table 3: decoded discovery with tabular variables
Dd = P["disc"]
hdr = ["Representation", "Out of image F1", "Into image F1", "Into, oriented", "Skeleton F1", "Image graph F1"]
rows = []
for lab, k in (("Untrained twin (8u)", "c8|{}|floor"), ("24u, no prediction", "c24np|{}"), ("24u recipe", "c24|{}"),
               ("10u code batches", "cb10|{}"), ("8u code batches, best of 5 (seed 3)", "c8|{}")):
    r = [Dd[k.format(v)] for v in V]
    rows.append([lab] + [f"{r[0][m]:.2f} / {r[1][m]:.2f}" for m in
                         ("image_out_f1", "image_in_f1", "image_in_oriented", "skeleton_f1", "graph")])
o = Dd["oracle"]
rows.append(["True factors", f2(o["image_out_f1"]), f2(o["image_in_f1"]), f2(o["image_in_oriented"]),
             f2(o["skeleton_f1"]), f2(Dd["graph_truth"])])
table_png("tab3_discovery_decoded", hdr, rows, "PC on all seven factors read from the code, with tabular variables "
          "(T1 / FLAIR)", highlight=(4,),
          note="Supervised ridge readout of the seven factors, then PC (Fisher-Z, α .05) on 500 held-out subjects, "
               "10 tasks. Out: a factor drives exposure/outcome. Into: a tabular cause drives a factor. "
               "Image graph: PC among the 7 decoded factors (resampled).")

# Table 4: individual effects
C = P["cf"]
hdr = ["Effect varies with", "Tabular only", "Untrained 8u", "24u recipe", "10u code b.", "8u best of 5",
       "True factors", "True own parts"]
rows = [[m.replace("lr ", "left–right ")] + [f2(C[k][i]) for k in ("tabular", "floor_c8", "c24", "cb10", "c8",
                                                                     "oracle_factors", "oracle_own")]
        for i, m in enumerate(C["modifiers"])]
table_png("tab4_individual_effects", hdr, rows, "Individual treatment effects: R² of each subject's estimated effect",
          highlight=(0, 3), note="DR-learner, linear; mean over views (8u: best of 5, stage 64 seed 3; others: 2). Policy regret, "
                                 f"image-score task: 8u {C['c8_regret']:.3f}, 10u {C['cb10_regret']:.3f}, "
                                 f"24u {C['c24_regret']:.3f}, tabular only 0.089.")

# 7. setup diagram: the causal graph, anchors vs concealed
N = {"brain": (0.0, 0.5), "ventricle": (1.0, 1.0), "thickness": (1.0, 0.0), "burden": (2.2, 1.0),
     "temporal": (3.0, 0.0), "sulcal": (4.2, 0.0), "lr": (4.2, 1.0)}
E = [("brain", "ventricle"), ("brain", "thickness"), ("ventricle", "burden"), ("burden", "temporal"),
     ("thickness", "temporal"), ("temporal", "sulcal")]
anchors = {"brain", "ventricle", "thickness", "temporal"}
fig, ax = plt.subplots(figsize=(11, 4.4))
ax.set_xlim(-0.5, 4.7)
ax.set_ylim(-0.45, 1.35)
ax.axis("off")
for a_, b_ in E:
    ax.annotate("", xy=N[b_], xytext=N[a_], arrowprops=dict(arrowstyle="-|>", color=MUTE, lw=1.8, shrinkA=24,
                shrinkB=26, mutation_scale=20, ls="--" if a_ == "burden" else "-"))
for k, (x, y) in N.items():
    an = k in anchors
    ax.scatter([x], [y], s=1900, facecolor=INK if an else "white", edgecolor=INK if an else C8, lw=2.4,
               linestyle="-" if an else "--", zorder=3)
    ax.annotate({"lr": "left–right"}.get(k, k), (x, y), xytext=(0, -34), textcoords="offset points", ha="center",
                va="top", fontsize=15)
ax.text(2.6, 0.62, "weak", color=MUTE, fontsize=12)
ax.legend(handles=[Line2D([], [], marker="o", ls="", markerfacecolor=INK, markeredgecolor=INK, markersize=14,
                          label="measured anchor"),
                   Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=C8, markersize=14,
                          markeredgewidth=2, label="concealed: read through the block")],
          loc="upper left", bbox_to_anchor=(0.0, 1.08), frameon=False, fontsize=13, ncol=2)
ax.set_title("Synthetic causal model of the seven image factors", loc="left", fontsize=17, fontweight="bold",
             pad=26)
fig.text(0.01, -0.02, "Each child = leaky ReLU(weighted parents) + 0.4 × its own noise (the own part).",
         fontsize=11, color=MUTE)
save(fig, "fig0_causal_graph")

# 8. How image factors create confounding, and how the code is used to adjust for it
fig, ax = plt.subplots(figsize=(13, 7.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")
ax.add_patch(FancyBboxPatch((0.08, 1.72), 9.84, 4.12, boxstyle="round,pad=0.03,rounding_size=0.12",
                            facecolor="#f8fafc", edgecolor=RULE, linewidth=1.2, zorder=0))
ax.add_patch(FancyBboxPatch((0.08, 0.16), 9.84, 1.32, boxstyle="round,pad=0.03,rounding_size=0.12",
                            facecolor="#eef5ff", edgecolor="#b8d4f5", linewidth=1.2, zorder=0))
ax.text(0.3, 5.57, "DATA-GENERATING PROCESS", fontsize=12, fontweight="bold", color=MUTE)
ax.text(0.3, 1.24, "ATE ESTIMATION (separate from the data-generating process)", fontsize=12,
        fontweight="bold", color=MUTE)


def causal_box(center, size, text, face, edge, fontsize=11):
    x, y = center
    width, height = size
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                boxstyle="round,pad=0.1,rounding_size=0.1",
                                facecolor=face, edgecolor=edge, linewidth=1.5, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=INK, zorder=4)


def causal_arrow(start, end, color=MUTE, linestyle="-", linewidth=1.8):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, shrinkA=5, shrinkB=5,
                                 linewidth=linewidth, color=color, linestyle=linestyle, zorder=2))


causal_arrow((2.4, 4.75), (2.85, 4.75))
causal_arrow((2.4, 3.05), (2.85, 3.05))
causal_arrow((5.0, 4.52), (5.6, 4.05))
causal_arrow((4.925, 3.28), (5.6, 3.75))
causal_arrow((7.1, 4.02), (7.85, 4.62))
causal_arrow((7.1, 3.78), (7.7, 3.1))
causal_arrow((7.1, 2.17), (7.75, 2.82))
causal_arrow((8.7, 4.43), (8.7, 3.45))

causal_box((1.35, 4.75), (2.1, 1.0), "Image factors z₁…z₇\nstandardized values", "#e7f0ff", C8, fontsize=10)
causal_box((3.9, 4.75), (2.05, 1.0), "Hidden score S\nnormalized ±1 sum\nsigns vary by task", "#ede9fe", "#8064a2", fontsize=9.5)
causal_box((1.35, 3.05), (2.1, 0.85), "W₁, W₂\ncorrelated covariates", "#fff3e8", C24, fontsize=10)
causal_box((3.9, 3.05), (2.05, 0.85), "Tabular score T\n(W₁ + W₂) / √3.2", "#fff3e8", C24, fontsize=10)
causal_box((6.3, 3.9), (1.6, 0.9), "Shared index L\n= S + T", "#f0f0f2", REF)
causal_box((8.7, 4.85), (1.65, 0.8), "Treatment A\nBernoulli(e)\ne = 0.1 + 0.8σ(L)", "#ffe9e8", "#c65b53", fontsize=9.5)
causal_box((8.7, 3.0), (2.0, 0.9), "Observed Y\nY₀ + A; effect = 1", "#e7f6ef", "#458a69")
causal_box((6.3, 2.15), (1.5, 0.68), "W₃\noutcome only", "#fff3e8", C24)
ax.text(8.98, 4.02, "+1", fontsize=10, color=MUTE, ha="left", va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

causal_box((2.5, 0.73), (3.7, 0.72), "Per view: 8-unit code C (proxy) + W₁, W₂, W₃", "#ffffff", C8, fontsize=10.5)
causal_box((6.4, 0.73), (2.25, 0.72), "5-fold cross-fitted\nAIPW estimator", "#ffffff", REF, fontsize=10)
causal_box((8.95, 0.73), (1.55, 0.72), "Estimate vs\ntrue ATE = 1", "#ffffff", "#458a69", fontsize=10)
causal_arrow((4.35, 0.73), (5.25, 0.73))
causal_arrow((7.55, 0.73), (8.15, 0.73))
ax.set_title("How the image factors confound the treatment-effect estimate", loc="left", fontsize=17,
             fontweight="bold", pad=14)
save(fig, "fig7_ate_confounding")

print("wrote", sorted(p.name for p in OUT.iterdir()))
