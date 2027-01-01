"""Stage 407, second round: questions A and B (RULES-2.md). Counts, averages and a list without names. python score2.py  (after predict and read in out2)"""
import json, collections
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent; import sys; sys.path.insert(0, str(S)); import check407 as K
P, R, G, T = (json.loads(f.read_text()) for f in (S / "out2/predictions.json", S / "out2/read.json", S / "groups2.json", S / "truth2.json")); V = ("T1", "FLAIR")
k = sorted(P); g = np.array([G[n] for n in k]); low = {t: np.array([min(P[n][v][t]["worst"] for v in V) for n in k]) for t in ("main", "exact", "simple")}
read = np.array([min(R[n][v]["worst"] for v in V) for n in k]); paper = np.array([T[n] for n in k]); kind = np.array([next(w for w, s in (("autoencoder", "ae_recon"), ("scan-only", "scanonly"), ("20,000 people", "n20k"), ("visits", "visits"), ("recipe", "")) if s in n) for n in k])
units = np.array([n.split("_c")[-1].split("_")[0] for n in k])


def count(flag, miss):
    a, b, c, d = int((flag & miss).sum()), int(miss.sum()), int((flag & ~miss).sum()), int((~miss).sum()); return a, b, c, d


def line(w, x, miss, at):
    a, b, c, d = count(x[w] < at, miss[w]); return f"flagged {a} of {b} under the line, wrongly flagged {c} of {d}"


ab = np.isin(g, ["a", "b"]); assert ab.sum() == 77
for q, miss, at in (("A, straight-line reading, .40", read < 0.4, 0.4), ("B, paper's grade, .20", paper == 0, 0.2)):
    a, b, c, d = count(low["main"][ab] < at, miss[ab])
    word = ("CAN'T TELL" if min(b, d) < 10 else "PASS" if a >= 0.8 * b and d - c >= 0.8 * d else "FAIL") if q[0] == "A" else ("PASS" if a >= 30 and d - c >= 32 else "FAIL")
    print(f"\n{q}: {word}. main: {line(ab, low['main'], miss, at)}\n   described: exact {line(ab, low['exact'], miss, at)}; simple {line(ab, low['simple'], miss, at)}")
    for w, name in [(g == x, "group " + x) for x in sorted(set(g))] + [((kind == a_) & (units == b_) & (g == c_), f"{c_}: {a_}, {b_} units") for c_, a_, b_ in sorted(set(zip(g, kind, units)))]: print(f"   {name}: main {line(w, low['main'], miss, at)}; exact {line(w, low['exact'], miss, at)}")
for name, w in (("a and b", ab), ("c", g == "c"), ("all", np.ones(len(k), bool))):
    if not w.any(): continue
    n2 = [n for n, x in zip(k, w) if x]; print(f"\n{name}: {w.sum()} networks")
    for t in ("main", "exact", "simple"):
        x, y = (np.array([[f(n, v) for v in V] for n in n2]).ravel() for f in (lambda n, v: P[n][v][t]["worst"], lambda n, v: R[n][v]["worst"])); one, two = (np.array([[f(n, v)["own"][q] for q in K.NAMES] for n in n2 for v in V]) for f in (lambda n, v: P[n][v][t], lambda n, v: R[n][v])); pairs = low[t][w & (paper == 1)][:, None] - low[t][w & (paper == 0)][None]
        print(f"  {t}: worst share off by {np.abs(x - y).mean():.3f} (bias {(x - y).mean():+.3f}, largest {np.abs(x - y).max():.2f}, r {np.corrcoef(x, y)[0, 1]:.3f}); own shares off by {np.abs(one - two).mean():.3f} (largest {np.abs(one - two).max():.2f}; without brain {np.abs(one - two)[:, 1:].mean():.3f}); above the paper's incomplete in {(pairs > 0).mean() if pairs.size else float('nan'):.3f} of pairs; same side of .40 as the reading {(((low[t] < 0.4) == (read < 0.4))[w]).sum()}")
    pairs = read[w & (paper == 1)][:, None] - read[w & (paper == 0)][None]; print(f"  the straight-line reading itself: above in {(pairs > 0).mean() if pairs.size else float('nan'):.3f} of pairs; within one variant, main {sum((low['main'][w & (kind == a_) & (units == b_) & (paper == 1)][:, None] > low['main'][w & (kind == a_) & (units == b_) & (paper == 0)][None]).sum() for a_, b_ in set(zip(kind, units)))} of {sum((w & (kind == a_) & (units == b_) & (paper == 1)).sum() * (w & (kind == a_) & (units == b_) & (paper == 0)).sum() for a_, b_ in set(zip(kind, units)))}")
o = np.argsort(read, kind="stable"); print("\nmain exact read paper group"); print(" ; ".join(f"{low['main'][i]:.2f} {low['exact'][i]:.2f} {read[i]:.2f} {paper[i]} {g[i]}" for i in o))
