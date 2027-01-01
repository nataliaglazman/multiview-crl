"""Does the draft rule give the known answers? Bias on quick check U2's 20 studies of 1,000 people (its own learner, fixed and tuned) for codes that exist. No training.
    python known306.py both|one|rule [PROCS]"""
import sys, time, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
import size306 as S; from size306 import U, B
FAM = {"contrastive 10": ("contrastive", 10), "contrastive 32": ("contrastive", 32), "simpler 10": ("second", 10), "simpler 128": ("second", 128), "autoencoder 8": ("autoencoder", 8), "autoencoder 10": ("autoencoder", 10), "autoencoder 16": ("autoencoder", 16)}
PC = (10, 16, 32, 64, 128); T = range(10, 30)
def x_of(name, seed, how):
    a, b = (S.P["t1"][:, :seed].astype(float), S.P["flair"][:, :seed].astype(float)) if name == "pc" else S.part((*FAM[name], seed))[:2]
    return {"T1": a, "FLAIR": b, "both": np.column_stack((a, b))}[how]
def job(name, seed, how, kind, control):
    _, z, _, adj, own, _ = U.load(S.REF); B.learner(kind); x = x_of(name, seed, how)
    if control: x = np.column_stack(((z - z.mean(0)) / z.std(0) * np.sqrt(np.mean(x.std(0) ** 2)), x))
    return f"{'true+' if control else ''}{name}|{seed}|{how}|{kind}", B.errors(z, adj, own, x, T, [np.arange(len(z))])
def boot(a, b, rng, n=10000):
    """Mean difference a - b over codes and studies; 95% interval resampling codes and studies."""
    d = []
    for _ in range(n): s = rng.integers(0, a.shape[1], a.shape[1]); d.append(a[rng.integers(0, len(a), len(a))][:, s].mean() - b[rng.integers(0, len(b), len(b))][:, s].mean())
    return float(a.mean() - b.mean()), *map(float, np.percentile(d, [2.5, 97.5]))
def word(g): return "catches up" if g[0] < .02 and g[2] < .04 else "does not catch up" if g[0] >= .04 and g[1] > .02 else "partly"
if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "rule":
        D = {}; [D.update(json.load(open(f"known_{k}.json"))) for k in ("both", "one")]; rng = np.random.default_rng(305); old = json.load(open(U.H / "u2_1000.json"))
        for n in ("contrastive 10", "contrastive 32", "simpler 10", "simpler 128"):
            m, w = FAM[n]
            for s in U.SEEDS[m, w]:
                for k in ("tuned", "fixed"): D[f"{n}|{s}|both|{k}"] = old[f"{m}{w}_s{s} / {k}"]
        arr = lambda n, h, k: np.array([D[f"{n}|{s}|{h}|{k}"] for s in U.SEEDS[FAM[n]]]) if n in FAM else np.array([D[f"pc|{n.split()[1]}|{h}|{k}"]]); names = [*FAM, *(f"pc {k}" for k in PC)]
        for h in ("both", "T1", "FLAIR"):
            ref = arr("contrastive 10", h, "tuned"); print(f"\n{h}: average bias tuned / fixed; gap to contrastive 10 (tuned) [95%]; draft rule")
            for n in names:
                try: a = arr(n, h, "tuned")
                except KeyError: continue
                g = boot(a, ref, rng); f = arr(n, h, "fixed").mean() if h == "both" else float("nan"); print(f"  {n:16s} {len(a):2d} codes  {a.mean():+.3f} / {f:+.3f}   {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]  {word(g)}")
        print("\nControl, both scans, true factors added at the code's scale (tuned / fixed):"); [print(f"  {k.split('|')[0]:20s} {k.split('|')[1]:>4s}  {np.mean(D[k]):+.3f} / {np.mean(D[k.replace('tuned', 'fixed')]):+.3f}") for k in D if k.startswith("true+") and k.endswith("tuned")]
        sys.exit()
    J = []
    if sys.argv[1] == "both":
        for k in ("tuned", "fixed"):
            J += [("pc", w, "both", k, c) for w in PC for c in (False, True)] + [(n, s, "both", k, False) for n in ("autoencoder 8", "autoencoder 10", "autoencoder 16") for s in U.SEEDS[FAM[n]]]
            J += [(n, next(iter(U.SEEDS[FAM[n]])), "both", k, True) for n in ("autoencoder 10", "autoencoder 16", "contrastive 10", "contrastive 32", "simpler 128")]
    else: J = [("pc", w, h, "tuned", False) for w in PC for h in ("T1", "FLAIR")] + [(n, s, h, "tuned", False) for n in ("autoencoder 10", "autoencoder 16", "contrastive 10") for s in U.SEEDS[FAM[n]] for h in ("T1", "FLAIR")]
    J.sort(key=lambda j: -(j[1] if j[0] == "pc" else 0)); json.dump(dict(Parallel(n_jobs=int(sys.argv[2]))(delayed(job)(*j) for j in J)), open(f"known_{sys.argv[1]}.json", "w")); print(f"{sys.argv[1]}: {len(J)} jobs, {time.time()-t:.0f} s")
