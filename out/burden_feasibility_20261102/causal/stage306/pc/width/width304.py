"""Stage 304, quick check U (rules in NOTES.md, written first): does width beyond the 7 shared factors cost the effect estimate or the causal graph?
No training: saved codes and stage 99's own tasks (eval.causal.tabular_benchmark and its saved settings).
    python width304.py effects | quarters | graphs [PROCS] ; python width304.py rule"""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
H = Path(__file__).resolve().parent; SIM = H.parent / "sim/codes"; SAVED = H / "saved"
sys.path.insert(0, "/Users/nataliaglazman/Desktop/PhD/projects/multiview-crl")
CO, AE, E2 = ("ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1", "ssl_ae_recon_restail_t104_causal_nofield_fixedpos",
              "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0")
SEEDS = {("contrastive", 8): range(6, 16), ("contrastive", 10): range(66, 76), ("contrastive", 12): (42, 3, 4), ("contrastive", 16): (*range(76, 81), 42, 3, 4),
         ("contrastive", 24): range(76, 81), ("contrastive", 32): range(76, 81), ("autoencoder", 8): range(6, 16), ("autoencoder", 10): range(66, 76),
         ("autoencoder", 16): range(76, 81), ("second", 8): (*range(6, 16), *range(16, 26)), ("second", 10): range(66, 76), ("second", 128): range(166, 171)}
LABEL = {"second": "contrastive, simpler network", "padded": "10 units + noise units"}  # the simpler network is stage 277's: ADNI model E512's
PADS = (32, 128); HOW = ("T1", "FLAIR", "both"); TASKS = range(10)


def file_of(model, width, seed):
    if model == "second":
        name = f"{E2}_c{width}_20k_s{seed}.npz"
    elif model == "autoencoder":
        name = f"{AE}_c{width}_20k_a100_s{seed}.npz"
    else:
        old = seed in (42, 3, 4); name = f"{CO}_c{width}_20k" + ("" if seed == 42 else f"_s{seed}" if old else f"_a100_s{seed}") + ".npz"
    return next(p for p in (H / "codes" / name, SIM / name) if p.exists())


def codes():
    return [(m, w, s) for (m, w), ss in SEEDS.items() for s in ss]


def load(code):
    """The benchmark's own reading of one code: factors, names, graph, own parts, and T1, FLAIR and both side by side."""
    import eval.causal.tabular_benchmark as TB
    z, names, adj, arms, ident, own = TB.load_arms({"c": file_of(*code)}, {}, "each", True)
    x = {"T1": arms["c / T1"]["X"], "FLAIR": arms["c / FLAIR"]["X"]}; x["both"] = np.column_stack((x["T1"], x["FLAIR"]))
    return TB, z, names, adj, own, x


def padded(x, seed, width):
    """Unrelated noise units added to each scan's code, up to `width` units per scan."""
    r = np.random.default_rng([304, seed, width]); add = lambda a: np.column_stack((a, r.standard_normal((len(a), width - a.shape[1]))))
    return np.column_stack((add(x["T1"]), add(x["FLAIR"])))


def blocks(code, x, one_scan):
    out = {f"{code[0]}{code[1]}_s{code[2]} / {h}": x[h] for h in (HOW if one_scan else HOW[2:])}
    if code[:2] == ("contrastive", 10):
        out.update({f"padded{w}_s{code[2]} / both": padded(x, code[2], w) for w in PADS})
    return out


def effects_one(code, people):
    """Every estimate of one code: 'all' = 1,000 people, one scan and both; 'quarters' = four separate groups of 250, both scans."""
    TB, z, names, adj, own, x = load(code); s = json.loads((SAVED / "stage99/tabular_rbf.json").read_text())["settings"]
    args = argparse.Namespace(**{**s, "effects_only": True}, bundles=None, floors=None, out=None, tables_dir=None)
    rows = [np.arange(len(z))] if people == "all" else np.array_split(np.random.default_rng(304).permutation(len(z)), 4); out = {}
    for r in rows:
        arms = {k: {"X": v[r], "kind": "trained", "label": k, "view": "both", "path": "", "width": v.shape[1], "meta": {}} for k, v in blocks(code, x, people == "all").items()}
        res = TB.benchmark(z[r], names, adj, arms, {}, own[r], args)
        for k in ("tabular", "oracle factors", *arms):
            out.setdefault(k, []).append([run["effects"][k]["ate"] - run["ate_truth"] for run in res["runs"]])
    return out, [float(z.sum()), float(own.sum())]


def graphs_one(code):
    """F1 of the graph found from the factors a kernel reader reads out of the code, as in the benchmark: 500 people to learn, 500 for the graph."""
    from sklearn.model_selection import train_test_split
    TB, z, names, adj, own, x = load(code); s = json.loads((SAVED / "stage99/tabular_rbfdecoder.json").read_text())["settings"]
    fit, held = train_test_split(np.arange(len(z)), test_size=s["graph_fraction"], random_state=s["split_seed"])
    B = {"oracle factors": z[held]} if code == ("contrastive", 10, 66) else {}
    B.update({k: TB.decode_factors(v, z, fit, held, s["decoder"]) for k, v in blocks(code, x, code[0] == "contrastive" and code[1] in (10, 32)).items()}); out = {}
    for t in TASKS:
        m = TB.simulate_tabular(z, seed=t, effect=s["effect"], heterogeneity=s["heterogeneity"], confounding=s["confounding"], overlap=s["overlap"], image_adjacency=adj, own_noise=own)
        rest = np.column_stack((m.covariates, m.causes, m.discovery_treatment, m.discovery_outcome))[held]; first = z.shape[1] + m.covariates.shape[1]
        for k, f in B.items():
            g = TB.score_discovery(np.column_stack((f, rest)), m.adjacency, alpha=s["alpha"], n_image_factors=z.shape[1], tabular_causes=range(first, first + m.causes.shape[1]))
            out.setdefault(k, []).append([g["f1"], g["edge_groups"]["image_tabular"]["f1"], g["edge_groups"]["within_image"]["f1"]])
    return out


def run(what, procs):
    t = time.time(); ks = codes(); res = {}
    if what == "graphs":
        for o in Parallel(n_jobs=procs)(delayed(graphs_one)(c) for c in ks): res.update(o)
    else:
        got = Parallel(n_jobs=procs)(delayed(effects_one)(c, "all" if what == "effects" else "quarters") for c in ks); same = {tuple(np.round(s, 6)) for _, s in got}
        assert len(same) == 1, "the codes do not share one set of people"
        for o, _ in got: res.update(o)
    (H / f"{what}.json").write_text(json.dumps(res)); print(f"{what}: {len(res)} arms from {len(ks)} codes in {time.time() - t:.0f} s")


def saved_scores(path, pick):
    d = json.loads(Path(path).read_text())
    return {(a["path"].split("/")[-1], "T1" if a["view"] == "1" else "FLAIR"): [pick(r, k) for r in d["runs"]] for k, a in d["arms"].items() if a["kind"] == "trained"}


def gate(E, G):
    """Largest difference from what stages 99, 123 and 136 saved, with one scan and 1,000 people."""
    e, g = {}, {}
    for p in (SIM / "stage123/tabular_rbf.json", SAVED / "stage136/tabular_rbf.json", SAVED / "stage99/tabular_rbf.json"): e.update(saved_scores(p, lambda r, k: r["effects"][k]["error"]))
    for p in (SAVED / "stage123/tabular_rbfdecoder.json", SAVED / "stage136/tabular_rbfdecoder.json", SAVED / "stage99/tabular_rbfdecoder.json"): g.update(saved_scores(p, lambda r, k: r["discovery"][k]["f1"]))
    de, dg = [], []
    for c in codes():
        for h in HOW[:2]:
            k, f = f"{c[0]}{c[1]}_s{c[2]} / {h}", (file_of(*c).name, h)
            if k in E and f in e: de.append(np.abs(np.array(E[k][0]) - e[f]).max())
            if k in G and f in g: dg.append(np.abs(np.array(G[k])[:, 0] - g[f]).max())
    return (float(max(de)), len(de)), (float(max(dg)), len(dg))


def word(d, costs, nothing, limit):
    """d = (difference, low, high), larger = worse."""
    return "extra width costs" if d[0] >= costs and d[1] > 0 else "extra width costs nothing" if d[0] < nothing and d[2] < limit else "not decided"


def rule():
    E, Q, G = (json.loads((H / f"{n}.json").read_text()) for n in ("effects", "quarters", "graphs")); (ge, ne), (gg, ng) = gate(E, G); ok = ge <= 1e-6 and gg <= 1e-6 and ne >= 100 and ng == 30
    L = [f"Gate: {'passes' if ok else 'FAILS'} (one scan, 1,000 people: largest difference {ge:.1e} over {ne} code-scans' estimates, {gg:.1e} over {ng} code-scans' graphs)"]
    rng = np.random.default_rng(304); names = [*SEEDS, *(("padded", w) for w in PADS)]; seeds = lambda n: SEEDS.get(n, SEEDS["contrastive", 10])
    val = lambda D, n, f: np.array([f(np.array(D[f"{n[0]}{n[1]}_s{s} / both"])) for s in seeds(n)]); bias = lambda a: a.mean(); rmse = lambda a: np.sqrt((a ** 2).mean()); f1 = lambda i: (lambda a: a[:, i].mean())
    L.append("Bias (true effect 1), 1,000 / 250 people: nothing from the scans %.3f / %.3f; true factors %+.3f / %+.3f; true factors' error size (RMSE) %.3f / %.3f" % (
        *(np.mean(D["tabular"]) for D in (E, Q)), *(np.mean(D["oracle factors"]) for D in (E, Q)), *(rmse(np.array(D["oracle factors"])) for D in (E, Q))))
    o = np.array(G["oracle factors"]).mean(0); L.append("Graph F1 with the true factors: all edges %.3f, factor-table edges %.3f, edges among factors %.3f" % tuple(o)); L.append("\nBoth scans                             codes | bias 1,000   bias 250 | RMSE 1,000  RMSE 250 | F1 all  F1 factor-table  F1 among factors")
    for n in names:
        L.append(f"{LABEL.get(n[0], n[0]):28s} {n[1]:4d} units {len(seeds(n)):4d}  | {val(E, n, bias).mean():8.3f} {val(Q, n, bias).mean():10.3f}  | {val(E, n, rmse).mean():8.3f} {val(Q, n, rmse).mean():10.3f}  | "
                 + "  ".join(f"{val(G, n, f1(i)).mean():.3f}" + " " * 7 * (i > 0) for i in range(3)))
    def diff(D, f, wide, ref, sign=1):
        a, b = (np.concatenate([val(D, n, f) for n in g]) for g in (wide, ref)); k = lambda v: v[rng.integers(0, len(v), (10000, len(v)))].mean(1); r = sign * (k(a) - k(b))
        return (float(sign * (a.mean() - b.mean())), *map(float, np.percentile(r, [2.5, 97.5])))
    say = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"; L.append("\nRule, both scans (positive = the wide codes do worse)" + ("" if ok else ": THE GATE FAILS, no verdict"))
    for t, wide, ref in (("A, 24 and 32 units against 10", [("contrastive", 24), ("contrastive", 32)], [("contrastive", 10)]), ("B, 128 units against 10 (simpler network)", [("second", 128)], [("second", 10)])):
        for m, d, lines in (("effect, 1,000 people", diff(E, bias, wide, ref), (.02, .01, .02)), ("effect, 250 people", diff(Q, bias, wide, ref), (.02, .01, .02)), ("graph, 1,000 people", diff(G, f1(0), wide, ref, -1), (.03, .015, .03))):
            L.append(f"  {t}; {m}: {say(d)}: {word(d, *lines)}")
    L.append("\nDescribed: noise units added to the ten 10-unit codes")
    for w in PADS:
        L.append(f"  up to {w} units: bias {say(diff(E, bias, [('padded', w)], [('contrastive', 10)]))} at 1,000 people, {say(diff(Q, bias, [('padded', w)], [('contrastive', 10)]))} at 250; graph F1 lower by {say(diff(G, f1(0), [('padded', w)], [('contrastive', 10)], -1))}")
    print("\n".join(L)); (H / "rules_u.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    rule() if sys.argv[1] == "rule" else run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
