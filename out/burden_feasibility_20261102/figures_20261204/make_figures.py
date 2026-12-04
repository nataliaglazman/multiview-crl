"""Figures for the 4 Dec meeting (ADNI plasma markers and the image code, stages 117-121). Reads only the stages'
aggregate reports; each figure is written as .png and .svg with a .csv of the numbers it plots.

    /home/ng24/miniconda3/envs/monai_env/bin/python out/burden_feasibility_20261102/figures_20261204/make_figures.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent / "causal"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 13, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "svg.fonttype": "none", "mathtext.default": "regular",
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})

BLUE, ORANGE, GREEN, GREY = "#0072B2", "#E69F00", "#009E73", "#999999"
MARKERS = ["ptau217", "ab42_40", "nfl", "gfap", "mmse"]
NAME = {"age": "Age", "male": "Sex", "education": "Education", "apoe4": "APOE4", "ptau217": "p-tau217",
        "ab42_40": "Aβ42/40", "nfl": "NfL", "gfap": "GFAP", "mmse": "MMSE", "image": "Image code"}
GROUPS = ["charts", "refs", "c64", "c256"]
GROUP_NAME = {"charts": "Charts\n(11 and 14 units)", "refs": "16 and 20 units\n(top 14 dirs)",
              "c64": "64 units\n(top 14 dirs)", "c256": "256 units\n(top 14 dirs)",
              "ae64": "Autoencoder\n(14 units, 64³ scans)"}
VIEWS = ("T1", "FLAIR")
TESTS = {"spline": ("Linear, age as spline", BLUE), "allspline": ("Linear, all covariates flexible", ORANGE),
         "kernel": ("Kernel (KCI)", GREEN)}


def load(path):
    return json.loads((CAUSAL / path).read_text())


def save(fig, name, rows):
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with open(HERE / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name} ({len(rows)} rows)")


def runs(group):
    """(report key prefix label, name) per code in a group."""
    if group == "charts":
        return [("16", "16"), ("20", "20")]
    return [(label, label) for label in load(f"stage118/{group}/graphs.json")["settings"]["labels"]]


# --- 1: the image against each marker, given age (spline) and sex, kernel test, all 570 subjects ---------------

def fig_markers():
    rows = []
    for group in GROUPS:
        b = load("stage117/age_check.json")["B"] if group == "charts" else load(f"stage118/{group}/graphs.json")["B"]
        for label, _ in runs(group):
            for kind in ("code", "twin"):
                for view in VIEWS:
                    e = b[f"all/{label}/{kind}/{view}/kernel"]
                    for m in MARKERS:
                        rows.append({"group": group, "run": label, "kind": kind, "view": view, "marker": m,
                                     "p_given_age_sex": e[m]["age_sex"]["p"], "p_marginal": e[m]["marginal"]["p"]})
    ae = load("stage124/s124_ae.json")["B"]
    for kind in ("code", "twin"):
        for view in VIEWS:
            e = ae[f"all/ae64/{kind}/{view}/kernel"]
            for m in MARKERS:
                rows.append({"group": "ae64", "run": "ae64", "kind": kind, "view": view, "marker": m,
                             "p_given_age_sex": e[m]["age_sex"]["p"], "p_marginal": e[m]["marginal"]["p"]})
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.2), sharey=True)
    for ax, group in zip(axes.flat, GROUPS + ["ae64"]):
        sub = [r for r in rows if r["group"] == group]
        for i, m in enumerate(MARKERS):
            for kind, dx, colour, face in (("code", -0.17, "black", "black"), ("twin", 0.17, GREY, "white")):
                y = [-np.log10(max(r["p_given_age_sex"], 1e-16)) for r in sub if r["marker"] == m and r["kind"] == kind]
                x = i + dx + np.linspace(-0.07, 0.07, len(y))
                ax.scatter(x, y, s=42, facecolors=face, edgecolors=colour, linewidths=1.3, zorder=3)
        ax.axhline(2, color="0.3", lw=1, ls="--", zorder=1)
        ax.set_xticks(range(len(MARKERS)), [NAME[m] for m in MARKERS])
        ax.set_title(GROUP_NAME[group].replace("\n", " "), fontsize=14)
        ax.set_xlim(-0.6, len(MARKERS) - 0.4)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$-\log_{10}\,p$ (given age, sex)")
    axes[0, 0].text(len(MARKERS) - 0.45, 2.15, "p = 0.01", ha="right", va="bottom", fontsize=12, color="0.3")
    handles = [Line2D([], [], marker="o", ls="", color="black", markersize=8, label="Trained"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=GREY, markersize=8,
                      markeredgewidth=1.3, label="Untrained (twin or\nstarting network)")]
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles=handles, loc="center", fontsize=14)
    fig.tight_layout()
    save(fig, "fig1_markers_given_age_sex", rows)


# --- 2: how often PC puts an NfL-image edge, per test (50 subsamples of 80%, all 570 subjects) ---------------------

def nfl_share(pairs, b=50):
    return sum(pairs.get("nfl|image", {}).values()) / b


def fig_nfl_edge():
    rows = []
    blocks = load("stage115/blocks.json")["graphs"]
    for group in GROUPS:
        lin = load(f"stage121/{group}/s121.json")["graphs"]
        ker = None if group == "charts" else load(f"stage118/{group}/graphs.json")["graphs"]
        for label, _ in runs(group):
            for kind in ("code", "twin"):
                for view in VIEWS:
                    key = f"all/{label}/{kind}/{view}"
                    share = {m: nfl_share(lin[f"{key}/pc/linear/{m}"]["pairs"]) for m in ("spline", "allspline")}
                    share["kernel"] = (blocks[f"{key}/kernel/knowledge@0.01"]["f"]["nfl"] if ker is None
                                       else nfl_share(ker[f"{key}/pc/kernel/single"]["pairs"]))
                    for test, v in share.items():
                        rows.append({"group": group, "run": label, "kind": kind, "view": view, "test": test,
                                     "share": round(v, 3)})
    lin = load("stage124/s124_ae_spline.json")["graphs"]
    with open(CAUSAL / "stage120/out/graphs.csv") as f:
        kernel = {(r["view"], kind): float(r[col]) for r in csv.DictReader(f)
                  if r["subset"] == "all" and r["test"] == "kernel" and r["graph"] == "knowledge" and r["factor"] == "nfl"
                  for kind, col in (("code", "autoencoder"), ("twin", "untrained_autoencoder"))}
    for kind in ("code", "twin"):
        for view in VIEWS:
            key = f"all/ae64/{kind}/{view}"
            share = {m: nfl_share(lin[f"{key}/pc/linear/{m}"]["pairs"]) for m in ("spline", "allspline")}
            share["kernel"] = kernel[(view, kind)]
            for test, v in share.items():
                rows.append({"group": "ae64", "run": "ae64", "kind": kind, "view": view, "test": test,
                             "share": round(v, 3)})
    groups = GROUPS + ["ae64"]
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    width = 0.26
    for ax, kind in zip(axes, ("code", "twin")):
        for g, group in enumerate(groups):
            for t, (test, (label, colour)) in enumerate(TESTS.items()):
                v = [r["share"] for r in rows if r["group"] == group and r["kind"] == kind and r["test"] == test]
                x = g + (t - 1) * width
                ax.bar(x, np.mean(v), width * 0.9, color=colour, alpha=0.85, label=label if g == 0 else None)
                ax.scatter(x + np.linspace(-0.07, 0.07, len(v)), v, s=16, color="black", zorder=3)
        ax.set_ylim(0, 1.05)
        ax.set_title("Trained" if kind == "code" else "Untrained (twin or starting network)", loc="left", fontsize=15)
        ax.axvline(len(GROUPS) - 0.5, color="0.6", lw=1, ls=":")
    axes[1].set_xticks(range(len(groups)), [GROUP_NAME[g] for g in groups])
    axes[0].legend(loc="upper right", ncol=3, bbox_to_anchor=(1, 1.16))
    fig.supylabel("Fraction of subsamples with NfL-image edge", fontsize=15)
    fig.tight_layout()
    save(fig, "fig2_nfl_image_edge_by_test", rows)


# --- 3: stage 121 part A, synthetic data with GFAP as a non-linear common cause of NfL and the image -----------------

def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - h, 0.0), min(c + h, 1.0)


def fig_synthetic():
    s = load("stage121/s121_synthetic.json")
    n = s["settings"]["draws"]
    names = {"N0": "No link\nlinear confounder", "N1": "No link\nnon-linear confounder",
             "N2": "Real link\nlinear confounder", "N3": "Real link\nnon-linear confounder"}
    rows = []
    for sc in names:
        for test in ("spline", "allspline"):
            f = s["f"][sc][test]
            lo, hi = wilson(round(f * n), n)
            rows.append({"scenario": sc, "gamma": s["settings"]["scenarios"][sc]["gamma"],
                         "kappa": s["settings"]["scenarios"][sc]["kappa"], "test": test, "fraction": f,
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3), "datasets": n})
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for t, (test, shape) in enumerate((("spline", "o"), ("allspline", "s"))):
        r = [x for x in rows if x["test"] == test]
        x = np.arange(len(names)) + (t - 0.5) * 0.22
        f = np.array([q["fraction"] for q in r])
        err = np.array([[q["fraction"] - q["ci_low"] for q in r], [q["ci_high"] - q["fraction"] for q in r]])
        ax.errorbar(x, f, yerr=err, fmt=shape, color=TESTS[test][1], markersize=10, capsize=5, lw=1.6,
                    label=TESTS[test][0])
    ax.set_xticks(range(len(names)), list(names.values()))
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(-0.04, 1.08)
    ax.set_ylabel(f"Fraction of {n} simulated datasets\nwith an NfL-image edge (PC)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig3_synthetic_check", rows)


# --- 4: consensus graphs (PC, all subjects, MMSE as a sink), trained against untrained twin ------------------------

POS = {"male": (0.0, 6.0), "age": (0.0, 4.0), "apoe4": (0.0, 0.6), "image": (3.6, 6.0), "nfl": (3.6, 4.0),
       "gfap": (3.6, 2.45), "ptau217": (6.8, 3.1), "ab42_40": (6.8, 0.6), "mmse": (9.6, 6.0),
       "education": (9.6, 3.1)}
DRAWN = {"solid": "both", "majority": "both", "one test": "one", "inconsistent": "some"}
STYLE = {"both": "-", "one": (0, (4, 3)), "some": (0, (1, 2.5))}


def drawn(e):
    """Solid and majority: both tests; one test; or the tests disagree but at least half of all graphs have it."""
    if e["tier"] != "inconsistent":
        return e["tier"] in DRAWN
    return e["by test"]["linear"] + e["by test"]["kernel"] >= e["of"]


def draw_nodes(ax, title):
    ax.set_title(title, fontsize=15, pad=12)
    ax.set_xlim(-1.2, 10.8)
    ax.set_ylim(-0.2, 6.8)
    ax.axis("off")
    boxes = {}
    for node, (x, y) in POS.items():
        face = "#d7e8f5" if node == "image" else "white"
        boxes[node] = ax.text(x, y, NAME[node], ha="center", va="center", fontsize=14, zorder=4,
                              bbox={"boxstyle": "round,pad=0.4", "fc": face, "ec": "black", "lw": 1.2})
    return boxes


def draw_edges(ax, boxes, edges):
    """Each edge runs from box edge to box edge (call after the canvas has drawn the boxes)."""
    renderer, inverse = ax.figure.canvas.get_renderer(), ax.transData.inverted()
    half = {}
    for node, t in boxes.items():
        (x0, y0), (x1, y1) = inverse.transform(t.get_bbox_patch().get_window_extent(renderer).get_points())
        half[node] = ((x1 - x0) / 2, (y1 - y0) / 2)

    def inside(node, dx, dy):
        hw, hh = half[node]
        return min(hw / abs(dx) if dx else np.inf, hh / abs(dy) if dy else np.inf)

    for e in edges:
        if not drawn(e):
            continue
        a, b, mark = e["a"], e["b"], e["mark"]
        if mark == "<--":
            a, b, mark = b, a, "-->"
        at_image = "image" in (a, b)
        colour = BLUE if at_image else "0.35"
        style = "-|>" if mark == "-->" else "-"
        (xa, ya), (xb, yb) = POS[a], POS[b]
        dx, dy = xb - xa, yb - ya
        ta, tb = inside(a, dx, dy), 1 - inside(b, dx, dy)
        ax.annotate("", xy=(xa + tb * dx, ya + tb * dy), xytext=(xa + ta * dx, ya + ta * dy), zorder=2,
                    arrowprops={"arrowstyle": style, "color": colour, "lw": 2.2 if at_image else 1.4,
                                "ls": STYLE[DRAWN[e["tier"]]],
                                "shrinkA": 3, "shrinkB": 3, "mutation_scale": 20})


def fig_graph(group, name, title, source=None, twin="Untrained twin"):
    c = load(source or f"stage119/{group}/consensus.json")["consensus"]["sink"]["pc"]["all"]
    rows = [{"group": group, "kind": kind, "a": e["a"], "b": e["b"], "mark": e["mark"], "tier": e["tier"],
             "linear": e["by test"]["linear"], "kernel": e["by test"]["kernel"], "of": e["of"],
             "drawn": drawn(e)} for kind in ("code", "twin") for e in c[kind]]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    boxes = [draw_nodes(axes[0], f"Trained, {title}"), draw_nodes(axes[1], f"{twin}, {title}")]
    handles = [Line2D([], [], color="0.2", lw=1.8, label="both tests"),
               Line2D([], [], color="0.2", lw=1.8, ls=STYLE["one"], label="one test only"),
               Line2D([], [], color="0.2", lw=1.8, ls=STYLE["some"], label="tests disagree")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.canvas.draw()
    for ax, b, kind in zip(axes, boxes, ("code", "twin")):
        draw_edges(ax, b, c[kind])
    save(fig, name, rows)


if __name__ == "__main__":
    fig_markers()
    fig_nfl_edge()
    fig_synthetic()
    fig_graph("c64", "fig4a_graph_64units", "64 units")
    fig_graph("charts", "fig4b_graph_charts", "charts (11 and 14 units)")
    fig_graph("ae64", "fig4c_graph_autoencoder", "autoencoder (14 units)", "stage124/s124_ae_consensus.json",
              "Untrained network")
