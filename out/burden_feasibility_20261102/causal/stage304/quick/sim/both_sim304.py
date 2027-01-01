"""Stage 304, quick check S (rule.txt, written first): does the contrastive code's smaller effect bias in simulation survive when each model gets both
scans? Stage 123's effect task (eval.causal.tabular_benchmark, its saved settings) on its 40 codes, plus stage 136's ten at 16 units. No training.
    python both_sim304.py effects | readout | rule"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
H = Path(__file__).resolve().parent; C = H / "codes"; REPO = Path("/Users/nataliaglazman/Desktop/PhD/projects/multiview-crl"); sys.path[:0] = [str(REPO), str(C / "stage96")]
AE, CO = "ssl_ae_recon_restail_t104_causal_nofield_fixedpos", "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1"
SEEDS = {8: range(6, 16), 10: range(66, 76), 16: range(76, 81)}; HOW = ("T1", "FLAIR", "both"); MODELS = ("autoencoder", "contrastive")

def paths():
    return {f"{m}{w}_s{s}": C / f"{p}_c{w}_20k_a100_s{s}.npz" for w, ss in SEEDS.items() for s in ss for m, p in zip(MODELS, (AE, CO))}

def load(labels):
    import eval.causal.tabular_benchmark as TB
    z, names, adj, arms, ident, own = TB.load_arms({k: v for k, v in paths().items() if k in labels}, {}, "each", True)
    for k in labels:
        a, b = arms[f"{k} / T1"], arms[f"{k} / FLAIR"]; x = np.column_stack((a["X"], b["X"])); arms[f"{k} / both"] = {**a, "X": x, "view": "both", "width": x.shape[1]}
    return TB, z, names, adj, arms, ident, own

def one(labels, settings):
    TB, z, names, adj, arms, ident, own = load(labels)
    r = TB.benchmark(z, names, adj, arms, ident, own, argparse.Namespace(**settings, bundles=None, floors=None, out=None, tables_dir=None))
    return {k: [run["effects"][k]["error"] for run in r["runs"]] for k in r["runs"][0]["effects"]}, {k: [run["effects"][k]["ate"] for run in r["runs"]] for k in r["runs"][0]["effects"]}

def effects():
    t = time.time(); old = json.loads((C / "stage123/tabular_rbf.json").read_text()); ks = list(paths()); err, ate = {}, {}
    for e, a in Parallel(n_jobs=6)(delayed(one)(ks[i::16], old["settings"]) for i in range(16)): err.update(e); ate.update(a)
    ren = lambda k: k.replace("autoencoder", "ae").replace("contrastive8", "c8").replace("contrastive10", "p10"); worst = n = 0
    for k, v in ate.items():
        for i, run in enumerate(old["runs"]):
            if ren(k) in run["effects"]: worst = max(worst, abs(v[i] - run["effects"][ren(k)]["ate"])); n += 1
    json.dump({"error": err, "gate": {"largest_gap": worst, "compared": n, "passes": n == 40 * 2 * 10 + 3 * 10 and worst <= 1e-6}}, open(H / "effects.json", "w"))
    print(f"{len(err)} arms in {time.time()-t:.0f} s; gate: largest gap {worst:.1e} over {n} saved estimates")

def own_one(path):
    import nonlinear_complete as NC, own_directions as O
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, cross_val_predict
    d = np.load(path, allow_pickle=True); own = O.standardized(np.asarray(d["z_own"], float)); a, b = np.asarray(d["emb_view1"], float), np.asarray(d["emb_view2"], float); out = {}
    for h, x in zip(HOW, (a, b, np.column_stack((a, b)))):
        p = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), NC.GRID, cv=3), O.standardized(x), own, cv=O.FOLDS)
        out[h] = {"own": (1 - np.mean((own - p) ** 2, 0) / own.var(0)).tolist(), "spectrum": NC.spectrum(own, p).tolist()}
    return out

def readout():
    t = time.time(); ks = list(paths()); rows = dict(zip(ks, Parallel(n_jobs=5)(delayed(own_one)(paths()[k]) for k in ks))); old = json.loads((C / "stage135/readout.json").read_text())["codes"]
    ren = lambda k: k.replace("autoencoder", "ae").replace("contrastive8", "c8").replace("contrastive10", "p10")
    gap = max(np.abs(np.array(rows[k][v]["own"]) - old[ren(k)][v]["own_r2"]).max() for k in ks if ren(k) in old for v in HOW[:2])
    json.dump({"codes": rows, "largest_gap": float(gap)}, open(H / "readout.json", "w")); print(f"{len(rows)} codes in {time.time()-t:.0f} s; largest gap to stage 135's own parts {gap:.1e}")

def rule():
    d = json.loads((H / "effects.json").read_text()); e = d["error"]; g = d["gate"]; L = [f"Gate: {'passes' if g['passes'] else 'FAILS'} (largest gap {g['largest_gap']:.1e}, {g['compared']} estimates)"]
    rng = np.random.default_rng(304); b = {(m, w, h): np.array([np.mean(e[f"{m}{w}_s{s} / {h}"]) for s in ss]) for w, ss in SEEDS.items() for m in MODELS for h in HOW}; G = {}
    L.append("Adjusting for nothing in the image %.3f; for the true factors %+.3f" % (np.mean(e["tabular"]), np.mean(e["oracle factors"])))
    for w, ss in SEEDS.items():
        for h in HOW:
            a, c = b["autoencoder", w, h], b["contrastive", w, h]; n = len(a); r = a[rng.integers(0, n, (10000, n))].mean(1) - c[rng.integers(0, n, (10000, n))].mean(1)
            G[w, h] = (a.mean() - c.mean(), *np.percentile(r, [2.5, 97.5])); L.append(f"{w:2d} units, {h:5s}: bias autoencoder {a.mean():.3f} [{a.min():.3f} to {a.max():.3f}], contrastive {c.mean():.3f} [{c.min():.3f} to {c.max():.3f}]; gap {G[w,h][0]:+.3f} [{G[w,h][1]:+.3f}, {G[w,h][2]:+.3f}]")
        L.append(f"          share of the one-scan gap left with both scans: {G[w,'both'][0] / np.mean([G[w,'T1'][0], G[w,'FLAIR'][0]]):.2f}")
    s = [G[w, "both"] for w in (8, 10)]
    v = "gate fails, no verdict" if not g["passes"] else "THE LEAD SURVIVES BOTH SCANS" if all(x[0] >= .02 and x[1] > 0 for x in s) else "THE LEAD IS GONE" if all(abs(x[0]) <= .01 for x in s) else "NOT DECIDED"
    L.append(f"Rule: {v}")
    if (H / "readout.json").exists():
        r = json.loads((H / "readout.json").read_text()); L.append(f"\nOwn parts (kernel readout, median over codes; largest gap to stage 135 {r['largest_gap']:.1e})"); names = json.loads((C / "stage123/tabular_rbf.json").read_text())["image_factors"]
        for w, ss in SEEDS.items():
            for h in HOW:
                for m in MODELS:
                    o = np.array([r["codes"][f"{m}{w}_s{s}"][h]["own"] for s in ss]); q = np.array([r["codes"][f"{m}{w}_s{s}"][h]["spectrum"] for s in ss])
                    L.append(f"  {w:2d} {h:5s} {m:11s} " + "  ".join(f"{n} {x:.2f}" for n, x in zip(names, np.median(o, 0))) + f" | directions below .40: median {np.median((q < .4).sum(1)):.0f}; codes with none {int(((q < .4).sum(1) == 0).sum())} of {len(ss)}")
    print("\n".join(L)); open(H / "rules.txt", "w").write("\n".join(L) + "\n")

if __name__ == "__main__": {"effects": effects, "readout": readout, "rule": rule}[sys.argv[1]]()
