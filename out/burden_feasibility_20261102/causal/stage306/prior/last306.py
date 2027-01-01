"""Last sizing for stage 306, known codes only, no training. avg: principal components on the headline's 100 studies (its fixed penalties). small: one study's error with 250 people. graph: F1 on 50 studies."""
import sys, time, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
import known306 as K; from known306 import S, U, B
def avg(w, h, truth):
    _, z, _, adj, own, _ = U.load(S.REF); B.learner("fixed"); x = K.x_of("pc", w, h)
    if truth: x = np.column_stack(((z - z.mean(0)) / z.std(0) * np.sqrt(np.mean(x.std(0) ** 2)), x))
    return [w, h, truth], B.errors(z, adj, own, x, range(100), [np.arange(len(z))])
def small(n, s, kind):
    _, z, _, adj, own, _ = U.load(S.REF); B.learner(kind); g = np.array_split(np.random.default_rng(3042).permutation(len(z)), 4); return [f"pc {s}" if n == "pc" else n, s, kind], B.errors(z, adj, own, K.x_of(n, s, "both"), range(10, 20), g)
def graph(n, s):
    from sklearn.model_selection import train_test_split
    TB, z, _, adj, own, _ = U.load(S.REF); q = json.loads((U.SAVED / "stage99/tabular_rbfdecoder.json").read_text())["settings"]; fit, held = train_test_split(np.arange(len(z)), test_size=q["graph_fraction"], random_state=q["split_seed"])
    f = TB.decode_factors(K.x_of(n, s, "both"), z, fit, held, q["decoder"]); out = []
    for t in range(50):
        m = TB.simulate_tabular(z, seed=t, effect=q["effect"], heterogeneity=q["heterogeneity"], confounding=q["confounding"], overlap=q["overlap"], image_adjacency=adj, own_noise=own); a = z.shape[1] + m.covariates.shape[1]
        out.append(TB.score_discovery(np.column_stack((f, np.column_stack((m.covariates, m.causes, m.discovery_treatment, m.discovery_outcome))[held])), m.adjacency, alpha=q["alpha"], n_image_factors=z.shape[1], tabular_causes=range(a, a + m.causes.shape[1]))["f1"])
    return [f"pc {s}" if n == "pc" else n, s], out
if __name__ == "__main__":
    t = time.time(); w, p = sys.argv[1], int(sys.argv[2])
    if w == "avg":
        R = Parallel(n_jobs=p)(delayed(avg)(k, h, False) for k in (128, 64, 32, 16) for h in U.HOW); R += Parallel(n_jobs=p)(delayed(avg)(k, "both", True) for k in (128, 64, 32)); H = json.load(open("headline.json")); rng = np.random.default_rng(305)
        for h in U.HOW:
            c = np.array([e for k, e in H if k[0] == "contrastive" and k[1] == 10 and k[3] == h])
            for (k, hh, tr), e in R:
                if hh == h and not tr: g = K.boot(np.array([e]), c, rng, 4000); print(f"{h:5s} pc {k:3d}: average bias {np.mean(e):+.3f} against {c.mean():+.3f}; gap {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}] -> {'caught up' if g[2] < .025 else 'still behind' if g[0] >= .025 and g[1] > 0 else 'partly'}")
        print("true factors added, both scans:", {k: round(float(np.mean(e)), 3) for (k, h, tr), e in R if tr})
    if w == "small":
        R = Parallel(n_jobs=p)(delayed(small)(n, s, k) for n, ss in (("pc", (128, 64, 32)), ("autoencoder 16", range(76, 81)), ("autoencoder 10", range(66, 71))) for s in ss for k in ("tuned", "fixed")); rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
        o2, o1 = (json.load(open(U.H / f"u2_{n}.json")) for n in (250, 1000)); k1 = json.load(open("known_both.json")); print("one study's error, both scans: 250 people tuned / fixed; 1,000 people tuned / fixed")
        for n in dict.fromkeys(r[0][0] for r in R):
            kk = (lambda k: [v for q, v in k1.items() if q.startswith(f"pc|{n.split()[1]}|both|{k}")]) if n[:2] == "pc" else (lambda k: [v for q, v in k1.items() if q.startswith(n + "|") and q.endswith(f"both|{k}")])
            print(f"  {n:15s} " + " / ".join(f"{np.mean([rm(e) for q, e in R if q[0] == n and q[2] == k]):.3f}" for k in ("tuned", "fixed")) + " ; " + " / ".join(f"{np.mean([rm(e) for e in kk(k)]):.3f}" for k in ("tuned", "fixed")))
        for n, (m, wd) in {"contrastive 10": ("contrastive", 10), "contrastive 32": ("contrastive", 32), "simpler 10": ("second", 10), "simpler 128": ("second", 128)}.items(): print(f"  {n:15s} " + " ; ".join(" / ".join(f"{np.mean([rm(o[f'{m}{wd}_s{s} / {k}']) for s in U.SEEDS[m, wd]]):.3f}" for k in ("tuned", "fixed")) for o in (o2, o1)))
    if w == "graph":
        R = Parallel(n_jobs=p)(delayed(graph)(n, s) for n, ss in (("pc", (128, 64, 16)), ("contrastive 10", range(66, 71)), ("autoencoder 10", range(66, 71)), ("autoencoder 16", range(76, 79))) for s in ss); print("graph F1, both scans, 50 studies (first ten):", {n: (round(float(np.mean([np.mean(e) for q, e in R if q[0] == n])), 3), round(float(np.mean([np.mean(e[:10]) for q, e in R if q[0] == n])), 3)) for n in dict.fromkeys(r[0][0] for r in R)})
    json.dump(R, open(f"last_{w}.json", "w")); print(f"{w}: {time.time()-t:.0f} s")
