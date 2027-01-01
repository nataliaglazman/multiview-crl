"""Eight plain figures for the talk. Every number is read from a saved result file.   python figs.py [1 2 ...]"""
import json, csv, sys, collections
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D = Path(__file__).resolve().parent; S = D / "data/sim"; OUT = D / "out"; OUT.mkdir(exist_ok=True)
J = lambda p: json.loads(Path(p).read_text())
plt.rcParams.update({"font.family": "Arial", "font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1, "xtick.major.size": 4, "ytick.major.size": 4,
                     "legend.frameon": False, "legend.fontsize": 13, "legend.handletextpad": .5, "pdf.fonttype": 42, "axes.labelsize": 14, "figure.facecolor": "white"})
CON, AE, REG, GREY, LIGHT, INK = "#0072B2", "#D55E00", "#009E73", "#8c8c8c", "#cfcfcf", "#222222"
FACTORS = ["Brain size", "Ventricles", "Lesion burden", "Cortical thickness", "Temporal lobe", "Left-right", "Sulcal width"]
A, A2, C = J(D / "data/adni.json"), J(D / "data/adni2.json"), {k: J(D / f"data/calc_{k}.json") for k in ("read", "links", "bias")}


def graph(p): return [np.mean(v, 0)[1] for k, v in C["links"].items() if k.startswith(p)]  # links between the scan's factors and the other variables, as on ADNI
def jit(n, w=.13): return np.zeros(1) if n == 1 else np.random.default_rng(n).permutation(np.linspace(-w, w, n))
def letters(axs, x=-.17, y=1.04):
    for a, l in zip(np.ravel(axs), "abcd"): a.text(x, y, l, transform=a.transAxes, fontsize=18, fontweight="bold", va="bottom", ha="left")
def bar(ax, x, runs, c, w=.62, dots=True):
    r = np.atleast_1d(np.asarray(runs, float)); ax.bar(x, r.mean(), w, color=c, zorder=2)
    if dots and len(r) > 1: ax.scatter(x + jit(len(r), w * .28), r, s=13, color=INK, alpha=.55, lw=0, zorder=3)
def dots(ax, x, runs, c, w=.13, s=26):
    r = np.asarray(runs, float); ax.scatter(x + jit(len(r), w), r, s=s, color=c, alpha=.6, lw=0, zorder=3); ax.plot([x - .24, x + .24], [np.median(r)] * 2, color=INK, lw=2, zorder=4)
def ticks(ax, xs, labels, size=13): ax.set_xticks(xs, labels, fontsize=size); ax.tick_params(axis="x", length=0)
def whisk(ax, x, v): ax.errorbar(x, v[0], [[v[0] - v[1]], [v[2] - v[0]]], color=INK, lw=1.3, capsize=4, zorder=4)
def key(ax, items, **k): ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=t) for t, c in items], handlelength=1, handleheight=1, **k)
def save(f, n):
    f.savefig(OUT / f"figure{n}.png", dpi=250)
    if PDF: PDF.savefig(f)
    plt.close(f)
PDF, KEEP = None, ("s1", "a10", "a20", "a40", "a63")


def fig1():
    f, ax = plt.subplots(2, 2, figsize=(11.5, 7.6), layout="constrained"); f.get_layout_engine().set(w_pad=.15, h_pad=.15); a, b, c, d = ax.ravel()
    rows, g = J(S / "stage295/run/scores.json")["rows"], collections.defaultdict(list)
    for v in rows.values():
        if v["group"].split("_")[0] in KEEP: g[v["group"].split("_")[0]].append(min(v[h]["r2"][6] for h in ("T1", "FLAIR")))
    r = J(W_SIM / "readout.json")["codes"]; full = [min(r[f"contrastive{w}_s{s}"][h]["own"][6] for h in ("T1", "FLAIR")) for w, ss in ((8, range(6, 16)), (10, range(66, 76))) for s in ss]
    xs, lab = range(6), ["5", "10", "20", "40", "63", "100"]
    for x, k in zip(xs, (*KEEP, None)): y = g[k] if k else full; a.scatter(x + jit(len(y), .16), y, s=22, color=CON, alpha=.6, lw=0, zorder=3)
    a.plot(xs, [.56, .65, .70, .74, .76, .78], color=INK, lw=1.8, marker="o", ms=5, zorder=2); a.axhline(0, color=LIGHT, lw=1, zorder=0)
    ticks(a, xs, lab); a.set(xlabel="Strength of the factor in the scan (%)", ylabel="Sulcal width read (R²)", ylim=(-.25, 1)); a.set_yticks((0, .25, .5, .75, 1)); a.text(-.3, .78, "Reader trained with labels"); a.text(-.3, .06, "Contrastive code")
    e = J(S / "stage307/read.json"); same, rand = ([v["both"] for k, v in e.items() if k.startswith(p)] for p in ("fixed", "random")); m = lambda q, k: np.mean([v["own"][k] if k != "m" else v["matching"] for v in q])
    for k, t, col in (("m", "Scans matched", INK), (1, "Ventricles", CON), (3, "Cortical thickness", CON), (6, "Sulcal width", CON)):
        y = (m(same, k), m(rand, k)); b.plot((0, 1), y, color=col, lw=2.2, marker="o", ms=7); b.text(1.06, y[1] + {1: .02, 3: -.025}.get(k, 0), t, va="center")
    b.set_xticks((0, 1), ("No easy cue", "Easy cue")); b.tick_params(axis="x", length=0); b.set(xlim=(-.25, 2.05), ylim=(0, 1.05), ylabel="Scans matched (share)\nor own part read (R²)")
    for x, (k, n, col) in enumerate(((6, 10, CON), (15, 15, CON), (8, 8, CON), (0, 5, CON))): c.bar(x, 100 * k / n, .62, color=col); c.text(x, 100 * k / n + 2.5, f"{k} of {n}", ha="center")
    ticks(c, range(4), ("8", "10", "16", "10, random\nbatches")); c.set(ylabel="Runs that keep all\nseven factors (%)", xlabel="Numbers per scan", ylim=(0, 112), yticks=(0, 50, 100))
    z = J(S / "stage307/effects_main.json")["six"]
    q = collections.defaultdict(list)
    for v in J(S / "stage303/result.json")["codes"]:
        if v["units"] == 10: q[v["dataset"], v["seed"]].append(v["bias_on"])
    pairs = [[np.mean(v) for k, v in z.items() if k.startswith(p)] for p in ("fixed", "random")] + [[np.mean(v) for k, v in q.items() if k[0] == p] for p in ("main", "S1")]
    for x, v in zip((0, 1, 2.4, 3.4), pairs): bar(d, x, v, CON, .62)
    print("1d", [(len(v), round(np.mean(v), 3)) for v in pairs]); ticks(d, (0, 1, 2.4, 3.4), ("No easy\ncue", "Easy\ncue", "Sulcal\nwidth kept", "Sulcal\nwidth lost")); d.set(ylabel="Bias of the\ntreatment effect", xlim=(-.6, 4), ylim=(0, .16), yticks=(0, .05, .1, .15)); letters(ax, -.2); save(f, 1)


def fig2():
    f, ax = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained", sharey=True); f.get_layout_engine().set(w_pad=.15)
    for a, t, n in zip(ax, ("whole", "own"), ("Whole factor (R²)", "Own part (R²)")):
        for p, col, dy in (("contrastive", CON, -.16), ("autoencoder", AE, .16)):
            v = np.array([q[t] for k, q in C["read"].items() if k.startswith(p)])
            for j in range(7): a.scatter(v[:, j], j + dy + jit(len(v), .07), s=26, color=col, alpha=.65, lw=0, zorder=3)
        a.set_yticks(range(7), FACTORS); a.set(xlim=(-.12, 1.02), ylim=(6.6, -.6), xlabel=n, xticks=(0, .2, .4, .6, .8, 1)); a.tick_params(axis="y", length=0); a.axvline(0, color=LIGHT, lw=1, zorder=0)
        for j in range(7): a.axhline(j, color="#ececec", lw=1, zorder=0)
    ax[0].legend(handles=[Line2D([], [], marker="o", ls="", ms=7, color=c, label=t) for t, c in (("Contrastive", CON), ("Autoencoder", AE))], loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=2, columnspacing=1.2); letters(ax, -.09); save(f, 2)


def fig3():
    f, ax = plt.subplots(1, 3, figsize=(13.3, 4.5), layout="constrained", gridspec_kw={"width_ratios": (1.8, 1.1, .85)}); f.get_layout_engine().set(w_pad=.12); a, b, c = ax
    h = collections.defaultdict(list)
    for k, e in J(W_WIDE / "headline.json"):
        if k[1] == 10 and k[3] == "both": h[k[0]].append(np.mean(e))
    pc = next(np.mean(e) for k, e in J(W_WIDE / "last_avg.json") if k == [64, "both", False]); ctl = J(S / "stage307/effects_seven.json")["control"]
    for x, (v, col) in enumerate(((np.mean(ctl["seven nothing"]), LIGHT), (h["autoencoder"], AE), (h["contrastive"], CON), (pc, GREY), (np.mean(ctl["seven true"]), INK))): bar(a, x, v, col)
    ticks(a, range(5), ("No scan", "Autoencoder", "Contrastive", "PCA", "True factors"), 12); a.set(ylabel="Bias of the treatment effect", ylim=(0, .7)); a.text(4, .012, "0.00", ha="center", fontsize=12)
    for x, (p, col) in enumerate((("autoencoder", AE), ("contrastive", CON), ("true", INK))): bar(b, x, graph(p), col)
    ticks(b, range(3), ("Autoencoder", "Contrastive", "True factors"), 12); b.set(ylabel="Causal graph score", ylim=(0, 1), yticks=(0, .25, .5, .75, 1))
    p = J(S / "stage184/synthetic.json")["widths"]["10"]["pairs"]
    for x, (q, col) in enumerate((("A_", AE), ("C_", CON))): dots(c, x, [np.mean([v[s]["kernel"]["a"] for s in ("T1", "FLAIR")]) for k, v in p.items() if k.startswith(q)], col, .2, 16)
    ticks(c, (0, 1), ("Autoencoder", "Contrastive"), 12); c.set(ylabel="Agreement between runs", ylim=(.5, 1), xlim=(-.6, 1.6)); letters(ax, -.12); save(f, 3)


def fig4():
    f, ax = plt.subplots(1, 3, figsize=(13.3, 4.6), layout="constrained", gridspec_kw={"width_ratios": (1.15, 1.15, .95)}); f.get_layout_engine().set(w_pad=.12); a, b, c = ax
    s = {**J(S / "stage302/run/scores.json")["rows"], **J(S / "stage302/run/scores_wr.json")["rows"]}
    for x, (g, col) in enumerate((("w", CON), ("wr", CON), ("rn", REG), ("rr", REG))): dots(a, x, [min(v[h]["r2"][3] for h in ("T1", "FLAIR")) for v in s.values() if v["group"] == g], col)
    a.axhline(0, color=LIGHT, lw=1, zorder=0); ticks(a, range(4), ("Whole\nbrain", "Whole brain,\nrandom\nbatches", "Region", "Region,\nrandom\nbatches"), 12); a.set(ylabel="Faint spot read (R²)", ylim=(-.2, .8))
    def arm(path, name):
        g = collections.defaultdict(list)
        for r in csv.DictReader(open(path)):
            if r["kind"] == name and r["condition"] == "on": g[r["seed"]].append(float(r["error"]))
        return [np.mean(v) for v in g.values()]
    p, p2 = S / "stage302/run/effect_fits.csv", S / "stage302/run/wr/effect_fits.csv"
    for x, (v, col) in enumerate(((arm(p, "alone"), CON), (arm(p2, "joined"), CON), (arm(p, "joined"), REG), (arm(p, "given"), GREY))): bar(b, x, v, col)
    ticks(b, range(4), ("Whole\nbrain", "+ second\nwhole brain", "+ region", "+ true\nspot"), 12); b.set(ylabel="Bias of the\ntreatment effect", ylim=(0, .13), yticks=(0, .05, .1))
    n = collections.Counter()
    for p, m in (("described_graph", {"W alone": 0, "W + Rr": 2}), ("described_graph_wr", {"W + Wr": 1})):
        for r in J(S / f"stage302/run/{p}.json"):
            if r["arm"] in m: n[m[r["arm"]], r["wrong at the spot"] > 0] += 1
    for x, col in enumerate((CON, CON, REG)): k, t = n[x, True], n[x, True] + n[x, False]; c.bar(x, 100 * k / t, .62, color=col); c.text(x, 100 * k / t + 2.5, f"{k} of {t}", ha="center")
    ticks(c, range(3), ("Whole\nbrain", "+ second\nwhole brain", "+ region"), 12); c.set(ylabel="Graphs with a false\nlink at the spot (%)", ylim=(0, 100), yticks=(0, 50, 100))
    letters(ax, -.17); save(f, 4)


def fig4b():
    f, ax = plt.subplots(1, 4, figsize=(13.3, 4.4), layout="constrained", gridspec_kw={"width_ratios": (1.5, 1, 1, 1)}); f.get_layout_engine().set(w_pad=.12); a, b, c, d = ax
    r = J(S / "stage308/prior/read_plain.json"); names = (("whole", CON), ("region", REG)); two = ("Whole\nbrain", "16\nregions")
    for x, get in enumerate((lambda v: np.mean(1 - np.array(v[4])), lambda v: np.mean(v[2]))):
        for dx, (p, col) in zip((-.19, .19), names): bar(a, x + dx, [get(v) for v in r if v[0].startswith(p)], col, .36)
    ticks(a, (0, 1), ("Whole factors", "Own parts")); a.set(ylabel="Seven factors read (mean R²)", ylim=(0, 1.18), yticks=(0, .25, .5, .75, 1)); key(a, (("Whole brain", CON), ("16 regions", REG)), loc="upper left", ncol=2, columnspacing=1, borderaxespad=0)
    for x, (p, col) in enumerate(names): bar(b, x, [np.mean(v) for k, v in C["bias"].items() if k.startswith(p)], col); bar(c, x, graph(p), col)
    b.set(ylabel="Bias of the treatment effect", ylim=(0, .13), yticks=(0, .05, .1)); c.set(ylabel="Causal graph score", ylim=(0, 1), yticks=(0, .25, .5, .75, 1))
    q = J(S / "stage300/run/seeds.json")
    for x, (k, col) in enumerate((("G128", CON), ("ER", REG))): dots(d, x, [v["kernel"] for v in q[f"whole/{k}/None/top"].values()], col, .16, 22)
    d.set(ylabel="Agreement between runs", ylim=(.5, 1), xlim=(-.6, 1.6)); [ticks(z, (0, 1), two) for z in (b, c, d)]; letters(ax, -.2); save(f, "4b")


def lines(ax, xs, series, xlabel, ylabel, ylim):
    for y, col, t, ls in series: ax.plot(range(len(xs)), y, color=col, lw=2.2, marker="o", ms=6, ls=ls, label=t)
    ax.set_xticks(range(len(xs)), xs); ax.set(xlabel=xlabel, ylabel=ylabel, ylim=ylim)


def fig5():
    f, ax = plt.subplots(1, 3, figsize=(13.3, 4.5), layout="constrained", gridspec_kw={"width_ratios": (1.1, 1.1, 1.1)}); f.get_layout_engine().set(w_pad=.12); a, b, c = ax
    fs = {r["name"]: r for r in A["features"] if r["family"] == "FreeSurfer whole"}; nm = [n for n in A["names"] if n in fs and fs[n]["twin"] not in ("", "nan")]; i = [A["names"].index(n) for n in nm]
    x = (np.array(A["strength"]["T1"]["whole"])[i] + np.array(A["strength"]["FLAIR"]["whole"])[i]) / 2 * 100; o = np.argsort(x); q = np.array_split(o, 8)
    for k, col, t in (("R_stop", CON, "Contrastive"), ("ae512", AE, "Autoencoder"), ("twin", GREY, "Untrained")): y = np.array([float(fs[n][k]) for n in nm]); a.plot([np.median(x[j]) for j in q], [y[j].mean() for j in q], color=col, lw=2.2, marker="o", ms=6, label=t)
    a.set_xscale("log"); a.set(xlabel="Scan differences that go\nwith the measure (%)", ylabel="Brain measure read (R²)", ylim=(0, .5)); a.set_xticks((.1, .3, 1), ("0.1", "0.3", "1")); a.minorticks_off(); a.legend(loc="upper left", borderaxespad=0)
    w = ("512", "256", "128", "64", "32", "16", "8"); g = lambda p: [A["width"]["own"][p + k]["point"]["point"] for k in w[::-1]]
    lines(b, w[::-1], ((g("C"), CON, "", "-"), (g("A"), AE, "", "-")), "Numbers per scan", "Own part read (R²)", (0, .3))
    m = A["mem272"]
    for x, (k, col) in enumerate((("E512", "#8fc1de"), ("Rstop", CON), ("ae512", AE))): bar(c, x, list(m[k].values()), col)
    ticks(c, range(3), ("Contrastive,\nfirst version", "Contrastive,\nfinal version", "Autoencoder"), 12); c.set(ylabel="Own-part R² lost from\ntraining to new people", ylim=(0, .55)); letters(ax, -.15); save(f, 5)


def fig6():
    f, ax = plt.subplots(1, 3, figsize=(13.3, 4.6), layout="constrained", gridspec_kw={"width_ratios": (1.25, .95, 1.05)}); f.get_layout_engine().set(w_pad=.12); a, b, c = ax
    one = lambda t, k: list(A["s305"][t][k]["seeds"].values()); both = lambda k: A["runs314"][k]["average"]
    for x, (u, v) in enumerate(((one("whole", "A512"), one("whole", "C512")), (one("own", "A512"), one("own", "C512")), (both("A"), both("R")))): bar(a, x - .19, u, AE, .36); bar(a, x + .19, v, CON, .36)
    ticks(a, range(3), ("Whole,\none scan", "Own part,\none scan", "Whole,\nboth scans")); a.set(ylabel="Brain measures read (R²)", ylim=(0, .42), yticks=(0, .1, .2, .3, .4)); key(a, (("Autoencoder", AE), ("Contrastive", CON)), loc="upper left", ncol=2, columnspacing=1, borderaxespad=0)
    p = A["leads512"]["whole"]; b.plot((0, 1), (0, 1), color=GREY, lw=1, zorder=1); b.scatter(p["y"], p["x"], s=16, color=CON, alpha=.55, lw=0, zorder=2); b.set(xlabel="Autoencoder (R²)", ylabel="Contrastive (R²)", xlim=(-.05, .95), ylim=(-.05, .95), xticks=(0, .3, .6, .9), yticks=(0, .3, .6, .9))
    r = A["r315"]; w = ("64", "128", "256", "512"); g = lambda k, s: [r[n][s]["point"] for n in k]
    lines(c, w, ((g(("R64", "R128", "R256", "R1"), "average"), CON, "Contrastive", "-"), (g(("P64t", "P128t", "P256t", "P1t"), "both"), AE, "Autoencoder, trained as long", "--"), (g(("P64", "P128", "P256", "P1"), "both"), AE, "Autoencoder", "-")), "Numbers per scan", "Brain measures read (R²)", (0, .42)); c.set_yticks((0, .1, .2, .3, .4)); c.legend(loc="lower left", borderaxespad=0, handlelength=1.8); letters(ax, -.14); save(f, 6)


def adni_bias(arm, case, how="a tenth"):
    if arm in ("R", "E"): return A2["one"][f"{case}, {how}"][arm]
    return next(v["rival"] for k, v in A2["pairs"].items() if v["code"] == arm and k.split("; ", 1)[1] == f"{case}; {how}")


def graph331(ax, g):
    for x, k in enumerate(("one", "both")):
        for dx, c, col in ((-.27, "A", AE), (0, "R", CON), (.27, "E", REG)): v = g["codes"][k][c]["score"]; bar(ax, x + dx, v[0], col, .25); whisk(ax, x + dx, v)
    top = g["codes"]["both"]["true"]["score"][0]; ax.axhline(top, color=INK, lw=1.2, ls=(0, (4, 3))); ax.set(ylabel="Causal graph score", ylim=(0, 1.32), yticks=(0, .25, .5, .75, 1)); ax.text(ax.get_xlim()[1], top + .02, "Measured values", ha="right")
    ticks(ax, (0, 1), ("One scan", "Both scans")); key(ax, (("Autoencoder", AE), ("Contrastive", CON), ("16 regions", REG)), loc="upper left", ncol=3, columnspacing=.9, borderaxespad=0); ax.set_title("2 mm scans", fontsize=14, pad=10)


def fig7():
    G = D / "data/s331.json"; four = G.exists(); f, ax = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained") if four else plt.subplots(1, 3, figsize=(13.3, 4.6), layout="constrained", gridspec_kw={"width_ratios": (1.35, 1.1, .75)})
    f.get_layout_engine().set(w_pad=.12, h_pad=.12); a, b, *rest = np.ravel(ax); light = "#F2B48A"
    g = [(adni_bias("A", c), adni_bias("R", c)) for c in ("lesion load, one scan", "lesion load, both scans")] + [tuple(A2["avg_codes"][f"{k}; a tenth"]["bias"] for k in "AR")]
    for x, (u, v) in enumerate(g): bar(a, x - .19, u[0], AE, .36); bar(a, x + .19, v[0], CON, .36); whisk(a, x - .19, u); whisk(a, x + .19, v)
    ticks(a, range(3), ("Lesion load,\none scan", "Lesion load,\nboth scans", "84 measures,\nboth scans"), 12); key(a, (("Autoencoder", AE), ("Contrastive", CON)), loc="upper left", ncol=2, columnspacing=1, borderaxespad=0)
    m = J(D / "data/s328.json")
    for x, k in enumerate(("one scan", "both scans")):
        for dx, v, col in ((-.27, m[f"{k}; own stop"]["rival"], AE), (0, m[f"{k}; partner's step"]["rival"], light), (.27, m[f"{k}; own stop"]["other"], CON)): bar(b, x + dx, v[0], col, .25); whisk(b, x + dx, v)
    ticks(b, (0, 1), ("84 measures,\none scan", "84 measures,\nboth scans"), 12); key(b, (("Autoencoder", AE), ("Autoencoder, trained as long", light), ("Contrastive", CON)), loc="upper left", borderaxespad=0, labelspacing=.25)
    for z, t in ((a, "2 mm scans"), (b, "1 mm scans, only the loss changed")): z.axhline(.63, color=INK, lw=1.2, ls=(0, (4, 3))); z.text(z.get_xlim()[1], .645, "No scan", ha="right"); z.set(ylabel="Bias of the treatment effect", ylim=(0, .98), yticks=(0, .2, .4, .6)); z.set_title(t, fontsize=14, pad=10)
    c = rest[-1]
    for x, (k, col) in enumerate((("A512", AE), ("C512", CON))): v = A["agree288"]["sides"][k]["kernel"]["a"]; c.scatter(x, v["median"], s=70, color=col, zorder=3)
    ticks(c, (0, 1), ("Autoencoder", "Contrastive"), 12); c.set(ylabel="Agreement between runs", ylim=(.5, 1), xlim=(-.6, 1.6))
    if four: graph331(rest[0], J(G))
    letters(np.ravel(ax), -.15, 1.05); save(f, 7)


def fig8():
    f, ax = plt.subplots(2, 2, figsize=(11.5, 7.6), layout="constrained"); f.get_layout_engine().set(w_pad=.15, h_pad=.15); a, b, c, d = ax.ravel()
    for x, t in enumerate(("whole", "own")): bar(a, x - .19, list(A["s305"][t]["C512"]["seeds"].values()), CON, .36); bar(a, x + .19, list(A["s305"][t]["R512"]["seeds"].values()), REG, .36)
    ticks(a, (0, 1), ("Whole", "Own part")); a.set(ylabel="Brain measures read (R²)", ylim=(0, .45), yticks=(0, .1, .2, .3, .4)); key(a, (("Whole brain", CON), ("16 regions", REG)), loc="upper left", ncol=2, columnspacing=1, borderaxespad=0)
    v = [A2["avg_codes"][f"{k}; a tenth"]["bias"] for k in "XRE"]
    for x, (y, col) in enumerate(zip(v, (LIGHT, CON, REG))): bar(b, x, y[0], col); whisk(b, x, y)
    ticks(b, range(3), ("No scan", "Whole brain", "16 regions")); b.set(ylabel="Bias of the\ntreatment effect", ylim=(0, .8), yticks=(0, .2, .4, .6, .8))
    for i, (v, col) in enumerate((((11, 14, 75), LIGHT), ((53, 26, 21), GREY), ((50, 21, 29), REG))):
        for x, y in enumerate(v): c.bar(x + (i - 1) * .27, y, .25, color=col)
    ticks(c, range(3), ("Right region", "Next to it", "Further away")); c.set(ylabel="Links in the graph (%)", ylim=(0, 100), yticks=(0, 25, 50, 75)); key(c, (("Chance", LIGHT), ("Regional PCA", GREY), ("16 regions", REG)), loc="upper left", ncol=3, columnspacing=.9, borderaxespad=0)
    g = A["agree305"]; k = lambda q: q["a_new"]["a_all"]["median"]; r = [k(q) for q in g["blocks"].values()]
    d.scatter(jit(16, .16), r, s=32, color=REG, alpha=.65, lw=0); d.scatter(1, k(g["refs"]["joined"]), s=80, color=REG); d.scatter(2, k(g["refs"]["C512"]), s=80, color=CON)
    ticks(d, range(3), ("Each region", "16 regions\njoined", "Whole brain")); d.set(ylabel="Agreement between runs", ylim=(.5, 1), xlim=(-.6, 2.6)); letters(ax, -.2); save(f, 8)


R0 = Path("/private/tmp/claude-502/s/794991359170/scratchpad/work/rules"); W_SIM, W_WIDE = R0 / "sim", R0 / "wide/s306/prior"
if __name__ == "__main__":
    from matplotlib.backends.backend_pdf import PdfPages
    if not sys.argv[1:]: PDF = PdfPages(OUT / "all_figures.pdf")
    for n in sys.argv[1:] or ("1", "2", "3", "4", "4b", "5", "6", "7", "8"):
        try: globals()[f"fig{n}"](); print("drew", n)
        except Exception as e: import traceback; print("FAILED", n); traceback.print_exc(limit=2)
    if PDF: PDF.close()
