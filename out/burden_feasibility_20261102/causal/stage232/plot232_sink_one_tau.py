"""Stage 232, post-hoc figures (16 Dec, after the results; not a rule): cognition as a sink, and one tau marker at a
time. Exact, full sample, from score.json's aggregate correlation matrices: the numbers of posthoc232_boxes.py's last
section and posthoc232_one_tau.py, recomputed here. Three PNGs in run/, each with a CSV twin.

    python plot232_sink_one_tau.py
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "stage226", HERE.parent / "stage225"):
    sys.path.insert(0, str(d))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import audit232_exact as AU  # noqa: E402
import posthoc232_merged as M  # noqa: E402
import score232 as S  # noqa: E402

OUT = HERE / "run"
BLUE, ORANGE, INK, INK2, FAINT = "#257de0", "#f47230", "#191919", "#666666", "#bdbdbd"
SEEDS = ("42", "1", "2")
SEED_MARK = {"42": "o", "1": "s", "2": "^"}
BOX, TAU, PT, COG = "box224", M.TAU, "ptau217", S.COG
OTHER = ["ab42_40", "nfl", "gfap"]
LABEL = {TAU: "tau PET", PT: "pTau217", "nfl": "NfL", BOX: "box 224", COG: "cognition"}

rep = json.loads((OUT / "score.json").read_text())
names, n, scores = rep["corr"]["names"], rep["subjects"], rep["scores"]
t0 = list(S.TIER0)
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": FAINT})


def test(R, nm, x, y, cond):
    idx = [nm.index(x), nm.index(y)] + [nm.index(c) for c in cond]
    P = np.linalg.inv(R[np.ix_(idx, idx)])
    r = -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])
    z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(n - len(cond) - 3)
    return r, math.erfc(abs(z) / math.sqrt(2))


def crit(k):
    return math.tanh(stats.norm.isf(0.005) / math.sqrt(n - k - 3))


def compute(cache=OUT / "sink_adjacency.json"):
    mats, adj = {}, {}
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    for s in SEEDS:
        R, nm = M.merged(np.array(rep["corr"]["by_seed"][s]), names, scores)
        mats[s] = (R, nm)
        for cog in (True, False):
            for drop in (None, PT, TAU):
                name = f"{s}|{cog}|{drop}"
                if name in saved:
                    adj[s, cog, drop] = {frozenset(e) for e in saved[name]}
                    continue
                keep = [k for k, c in enumerate(nm) if c not in scores and c != drop and (cog or c != COG)]
                Rk, nk = R[np.ix_(keep, keep)], [nm[k] for k in keep]
                _, _, cg = S.run_pc_t(AU.exact_data(Rk, n), nk)
                g = cg.G.graph
                adj[s, cog, drop] = {frozenset((a, b)) for i, a in enumerate(nk) for j, b in enumerate(nk)
                                     if i < j and g[i, j] != 0}
                saved[name] = sorted(sorted(e) for e in adj[s, cog, drop])
    cache.write_text(json.dumps(saved, indent=0))
    return mats, adj


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fig_cancellation(mats):
    rows = []
    for s in SEEDS:
        R, nm = mats[s]
        rbt, rbc, rtc = test(R, nm, BOX, TAU, t0)[0], test(R, nm, BOX, COG, t0)[0], test(R, nm, TAU, COG, t0)[0]
        partial = test(R, nm, BOX, TAU, t0 + [COG])[0]
        scale = math.sqrt((1 - rbc ** 2) * (1 - rtc ** 2))
        assert abs((rbt - rbc * rtc) / scale - partial) < 1e-9
        rows.append([s, rbt, rbc, rtc, -rbc * rtc, scale, partial])
    write_csv(OUT / "sink_cancellation.csv", ["seed", "r_box224_taupet_given_tier0", "r_box224_cognition_given_tier0",
                                             "r_taupet_cognition_given_tier0", "added_by_conditioning_on_cognition",
                                             "divisor", "partial_r_given_tier0_and_cognition"], rows)
    s, rbt, rbc, rtc, added, scale, partial = rows[0]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, gridspec_kw={"width_ratios": [1, 1.5]})
    ax0.set_xlim(0, 3)
    ax0.set_ylim(0, 3)
    ax0.axis("off")
    pos = {BOX: (0.55, 2.3), TAU: (2.45, 2.3), COG: (1.5, 0.55)}
    for k, (x, y) in pos.items():
        ax0.add_patch(FancyBboxPatch((x - 0.48, y - 0.22), 0.96, 0.44, boxstyle="round,pad=0.02,rounding_size=0.1",
                                     fc="#f4f4f4", ec=INK2, lw=1))
        ax0.text(x, y, LABEL[k], ha="center", va="center", fontsize=10)
    for a, b, r in ((BOX, COG, rbc), (TAU, COG, rtc)):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax0.add_patch(FancyArrowPatch((x0 + (x1 - x0) * 0.2, y0 + (y1 - y0) * 0.17),
                                      (x1 - (x1 - x0) * 0.2, y1 - (y1 - y0) * 0.17),
                                      arrowstyle="-|>", mutation_scale=13, lw=1.6, color=INK2))
        ax0.text((x0 + x1) / 2 + (-0.32 if a == BOX else 0.32), (y0 + y1) / 2, f"r {r:+.2f}", ha="center",
                 va="center", fontsize=9.5)
    ax0.plot([1.07, 1.93], [2.3, 2.3], color=BLUE, lw=2, ls=(0, (4, 2)))
    ax0.text(1.5, 2.48, f"r {rbt:+.2f}", ha="center", fontsize=9.5)
    ax0.text(1.5, 2.95, "If cognition is a sink (seed 42)", ha="center", fontsize=10.5, weight="bold")
    ax0.text(1.5, 0.02, "all r given age, sex and APOE4", ha="center", fontsize=8, color=INK2)
    band = crit(4)
    ax1.axhspan(-band, band, color="#f0f0f0", zorder=0)
    ax1.axhline(0, color=INK2, lw=0.8)
    bars = [(0, rbt, BLUE, f"{rbt:+.2f}"), (rbt, rbt + added, ORANGE, f"{added:+.2f}"), (0, partial, INK2,
                                                                                         f"{partial:+.2f}")]
    for i, (lo, hi, col, txt) in enumerate(bars):
        ax1.bar(i, hi - lo, bottom=lo, width=0.5, color=col, zorder=2)
        ax1.text(i, min(lo, hi) - 0.012, txt, ha="center", va="top", fontsize=10)
    ax1.plot([0.25, 0.75], [rbt, rbt], color=INK2, lw=0.8, zorder=1)
    ax1.set_xticks([0, 1, 2], ["box 224 – tau PET\nlink", "added by conditioning\non cognition\n"
                                f"(−1 × {rbc:+.2f} × {rtc:+.2f})", f"left after conditioning\n(({rbt:+.2f} {added:+.2f}) ÷ {scale:.2f})"])
    ax1.set_ylim(-0.33, 0.07)
    ax1.set_ylabel("partial correlation")
    ax1.spines[["top", "right", "bottom"]].set_visible(False)
    ax1.tick_params(axis="x", length=0)
    ax1.text(1.95, -band + 0.006, f"PC drops an edge inside ±{band:.2f}", ha="center", va="bottom", fontsize=7.5,
             color=INK2)
    ax1.set_title(f"Conditioning on a sink adds {added:+.2f}, which cancels the link", fontsize=10.5,
                  weight="bold")
    other = "; ".join(f"seed {r[0]}: {r[1]:+.2f} {r[4]:+.2f} → {r[6]:+.2f}" for r in rows[1:])
    fig.text(0.5, -0.04, f"Exact, full sample, 303 subjects, tau PET's two measures merged. Other seeds: {other}.\n"
             "If instead one shared cause (e.g. disease stage) drives all three, conditioning on cognition is right "
             "and the link is not real; these three correlations fit both.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "sink_cancellation.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


ROWS = [("age, sex, APOE4", lambda m, o: t0, None),
        ("+ cognition", lambda m, o: t0 + [COG], (True, None)),
        ("+ Aβ42/40, NfL, GFAP\nand the other tau marker", lambda m, o: t0 + OTHER + [o], (False, None)),
        ("+ Aβ42/40, NfL, GFAP\n(other tau marker left out)", lambda m, o: t0 + OTHER, (False, "other"))]


def fig_strength(mats, adj):
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=150, sharey=True)
    for ax, (m, o) in zip(axes, ((TAU, PT), (PT, TAU))):
        band = crit(3)
        ax.axvspan(-band, band, color="#f0f0f0", zorder=0)
        ax.axvline(0, color=INK2, lw=0.8)
        for i, (label, cond, graph) in enumerate(ROWS):
            y = len(ROWS) - 1 - i
            got = 0
            for j, s in enumerate(SEEDS):
                R, nm = mats[s]
                c = cond(m, o)
                r, p = test(R, nm, m, BOX, c)
                edge = None
                if graph is not None:
                    key = (s, graph[0], o if graph[1] == "other" else None)
                    edge = frozenset((m, BOX)) in adj[key]
                    got += edge
                out.append([LABEL[m], label.replace("\n", " "), s, len(c), r, p,
                            "" if graph is None else ("with cognition" if graph[0] else "without cognition")
                            + ("" if graph[1] is None else f", {LABEL[o]} left out"), "" if edge is None else int(edge)])
                ax.scatter(r, y + (j - 1) * 0.16, marker=SEED_MARK[s], s=46, zorder=3, lw=1.4,
                           facecolor=BLUE if edge else "white", edgecolor=BLUE if graph else INK2)
            ax.text(0.06, y, "no graph" if graph is None else f"edge {got} of 3", va="center", fontsize=8.5,
                    color=INK if got else INK2)
        ax.set_xlim(-0.30, 0.15)
        ax.set_title(f"{LABEL[m]} – box 224", fontsize=10.5, weight="bold")
        ax.set_xlabel(f"partial correlation with box 224, given …")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.text(-band + 0.004, len(ROWS) - 0.45, f"PC can't keep\nan edge inside ±{band:.2f}", fontsize=7.5,
                color=INK2, va="top")
    axes[0].set_yticks(range(len(ROWS)), [r[0] for r in ROWS][::-1])
    axes[0].set_ylim(-0.6, len(ROWS) - 0.4)
    for s in SEEDS:
        axes[1].scatter([], [], marker=SEED_MARK[s], facecolor="white", edgecolor=INK2, label=f"seed {s}")
    axes[1].scatter([], [], marker="o", facecolor=BLUE, edgecolor=BLUE, label="edge in PC's graph")
    axes[1].scatter([], [], marker="o", facecolor="white", edgecolor=BLUE, label="no edge")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Box 224's link to tau: past PC's line only with one tau marker and no cognition", fontsize=11.5,
                 weight="bold", y=1.0)
    fig.text(0.5, -0.15, "Exact, full sample, 303 subjects. Edges: row 2 from the graph with cognition, rows 3–4 from "
             "the graphs without it (cognition as a sink).\nPC drops an edge if any set of nodes separates the pair; "
             "the set shown is one of many (seed 2's tau PET link is separated by two other boxes and NfL).",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "sink_link_strength.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    write_csv(OUT / "sink_link_strength.csv", ["marker", "given", "seed", "conditioning_nodes", "partial_r", "p",
                                              "graph", "edge_in_graph"], out)


POS = {"nfl": (0.35, 1.15), PT: (1.35, 1.15), TAU: (2.35, 1.15), BOX: (0.85, 0.2), COG: (2.85, 0.2)}
NW, NH = 0.78, 0.34


def border(x0, y0, x1, y1, pad=0.04):
    dx, dy = x1 - x0, y1 - y0
    t = min((NW / 2 + pad) / abs(dx) if dx else 9, (NH / 2 + pad) / abs(dy) if dy else 9)
    return x0 + t * dx, y0 + t * dy


def fig_graphs(adj):
    out = []
    fig, axes = plt.subplots(3, 2, figsize=(9, 7.4), dpi=150)
    for r, (drop, rowname) in enumerate(((None, "both tau markers"), (PT, "tau PET only"), (TAU, "pTau217 only"))):
        for c, cog in enumerate((True, False)):
            ax = axes[r, c]
            ax.set_xlim(-0.15, 3.35)
            ax.set_ylim(-0.15, 1.5)
            ax.axis("off")
            shown = [k for k in POS if k != drop and (cog or k != COG)]
            for a in POS:
                for b in POS:
                    if a >= b or a not in shown or b not in shown:
                        continue
                    k = sum(frozenset((a, b)) in adj[s, cog, drop] for s in SEEDS)
                    out.append([rowname, "with cognition" if cog else "without cognition", LABEL[a], LABEL[b], k])
                    focus = BOX in (a, b) and ({a, b} & {TAU, PT})
                    if not focus and k < 2:
                        continue
                    (x0, y0), (x1, y1) = POS[a], POS[b]
                    p0, p1 = border(x0, y0, x1, y1), border(x1, y1, x0, y0)
                    if focus:
                        style = dict(color=BLUE, lw=2.2, ls="-" if k == 3 else (0, (4, 2))) if k else \
                            dict(color=FAINT, lw=1.2, ls=(0, (1, 2)))
                        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], zorder=1, **style)
                        ax.text((x0 + x1) / 2 + 0.05, (y0 + y1) / 2, f"{k} of 3", fontsize=8.5,
                                color=INK if k else INK2, ha="left", va="center",
                                bbox=dict(fc="white", ec="none", pad=0.6))
                    else:
                        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#8a8a8a", lw=1.5,
                                ls="-" if k == 3 else (0, (4, 2)), zorder=1)
            for k, (x, y) in POS.items():
                on = k in shown
                ax.add_patch(FancyBboxPatch((x - NW / 2, y - NH / 2), NW, NH,
                                            boxstyle="round,pad=0.01,rounding_size=0.08", zorder=2,
                                            fc="#f4f4f4" if on else "white", ec=INK2 if on else "#d0d0d0",
                                            lw=1.0, ls="-" if on else (0, (3, 2))))
                ax.text(x, y, LABEL[k] if on else f"{LABEL[k]}\n(left out)", ha="center", va="center",
                        fontsize=8.5 if on else 7.5, color=INK if on else "#a8a8a8", zorder=3)
            if r == 0:
                ax.set_title("cognition in the graph (as in stage 232)" if cog else
                             "cognition left out (cognition as a sink)", fontsize=10, weight="bold")
            if c == 0:
                ax.text(-0.25, 0.68, rowname, rotation=90, ha="center", va="center", fontsize=10, weight="bold")
    fig.suptitle("Is box 224 linked to a tau marker? Seeds (of 3) whose PC graph has the edge", fontsize=11.5,
                 weight="bold")
    fig.text(0.5, -0.02, "Lines show adjacency, not direction. Blue: box 224 – tau marker (dotted grey: in no seed). "
             "Grey: other edges among these nodes in 3 seeds (solid) or 2 (dashed).\nAge, sex, APOE4, Aβ42/40, GFAP and "
             "the other 31 boxes are in every graph but not shown. Exact, full sample, 303 subjects, α .01.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "sink_graphs.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    write_csv(OUT / "sink_graphs.csv", ["tau_markers", "cognition", "node_a", "node_b", "seeds_with_edge"], out)


if __name__ == "__main__":
    mats, adj = compute()
    fig_cancellation(mats)
    fig_strength(mats, adj)
    fig_graphs(adj)
    print("figures written")
