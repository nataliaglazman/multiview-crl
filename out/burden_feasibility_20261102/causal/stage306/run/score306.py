"""Stage 306's scorer (rules 1 to 4 and gates P, R, S, T in NOTES.md, written before any result). Runs on the Mac, on the simulated test people's codes; nothing is trained.
    python score306.py measure PROCS PART...    PART: ref (the contrastive codes) or a set in sets.json, which names each set's code files and training reports
    python score306.py rule SET                 writes rules_SET.txt
ONLY=small (or another measure's name) measures only that and keeps the rest of the saved file."""
import json, os, sys, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
H = Path(__file__).resolve().parent; W = Path("/private/tmp/claude-502/s/794991359170/scratchpad/work/rules")
sys.path[:0] = [str(W / "width"), str(W / "sim/codes/stage96")]
import width304 as U, width304b as B  # stage 304's quick checks: the paper's effect task, its fixed and its tuned penalties, the graph's scorer
C10, REFS = ("contrastive", 10), {"contrastive 10": ("contrastive", 10), "contrastive 32": ("contrastive", 32), "contrastive 128, simpler network": ("second", 128)}
AVERAGE, GROUPS, SMALL, BIG, GRAPH = range(100, 300), np.random.default_rng(306).permutation(1000).reshape(4, 250), range(200, 250), range(100, 120), range(100, 150)
COMPONENTS = {32: (.0031301632445358287, .002809743543955234), 64: (.001982876486048888, .0017270676936581761), 128: (.001587404028543434, .0013742295061159255)}  # gate T; 128 units: 100 components
HALF, BURDEN, HOW = .025, 2, ("both", "T1", "FLAIR")


def codes(part):
    """A set's codes, label to file."""
    if part == "ref": return {f"{n}|{s}": U.file_of(m, w, s) for n, (m, w) in REFS.items() for s in U.SEEDS[m, w]}
    return {f"{part}|{i}": Path(f) for i, f in enumerate(json.loads((H / "sets.json").read_text())[part]["codes"])}


def views(file):
    d = np.load(file, allow_pickle=True); a, b = (np.asarray(d[k], float) for k in ("emb_view1", "emb_view2")); return {"T1": a, "FLAIR": b, "both": np.column_stack((a, b))}


def truth():
    _, z, _, adj, own, _ = U.load((*C10, 66)); return z, adj, own


def readers(x, own):
    """Each factor's own part read from the code on held-out people, by the kernel reader and by straight lines; and the kernel reader's own-part directions."""
    import nonlinear_complete as NC, own_directions as O
    from sklearn.kernel_ridge import KernelRidge; from sklearn.linear_model import RidgeCV; from sklearn.model_selection import GridSearchCV, cross_val_predict
    x, own = O.standardized(x), O.standardized(own); r2 = lambda p: (1 - np.mean((own - p) ** 2, 0) / own.var(0)).tolist()
    k = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), NC.GRID, cv=3), x, own, cv=O.FOLDS); return {"kernel": r2(k), "line": r2(cross_val_predict(RidgeCV(alphas=np.logspace(-3, 4, 15)), x, own, cv=O.FOLDS)), "directions": NC.spectrum(own, k).tolist()}


def shared(v):
    """The share of the code's spread that the other scan's code predicts, mean of the two scans (described)."""
    from sklearn.linear_model import RidgeCV; from sklearn.model_selection import cross_val_predict
    out = []
    for a, b in (("T1", "FLAIR"), ("FLAIR", "T1")):
        y, x = v[a] - v[a].mean(0), (v[b] - v[b].mean(0)) / np.where(v[b].std(0) > 0, v[b].std(0), 1); out.append(1 - ((y - cross_val_predict(RidgeCV(alphas=np.logspace(-3, 4, 15)), x, y, cv=5)) ** 2).sum() / (y ** 2).sum())
    return float(np.mean(out))


def graph(x, z, adj, own):
    from sklearn.model_selection import train_test_split
    import eval.causal.tabular_benchmark as TB
    s = json.loads((U.SAVED / "stage99/tabular_rbfdecoder.json").read_text())["settings"]; fit, held = train_test_split(np.arange(len(z)), test_size=s["graph_fraction"], random_state=s["split_seed"]); f, out = TB.decode_factors(x, z, fit, held, s["decoder"]), []
    for t in GRAPH:
        m = TB.simulate_tabular(z, seed=t, effect=s["effect"], heterogeneity=s["heterogeneity"], confounding=s["confounding"], overlap=s["overlap"], image_adjacency=adj, own_noise=own); a = z.shape[1] + m.covariates.shape[1]
        out.append(TB.score_discovery(np.column_stack((f, np.column_stack((m.covariates, m.causes, m.discovery_treatment, m.discovery_outcome))[held])), m.adjacency, alpha=s["alpha"], n_image_factors=z.shape[1], tabular_causes=range(a, a + m.causes.shape[1]))["f1"])
    return out


def job(label, file, what):
    z, adj, own = truth(); v = views(file); x, all_ = v["both"], [np.arange(len(z))]
    if what.startswith("average "): B.learner("fixed"); return label, what, B.errors(z, adj, own, v[what.split()[1]], AVERAGE, all_)
    if what == "with truth": B.learner("fixed"); return label, what, B.errors(z, adj, own, np.column_stack(((z - z.mean(0)) / z.std(0) * np.sqrt(np.mean(x.std(0) ** 2)), x)), AVERAGE, all_)
    if what == "small": B.learner("tuned"); return label, what, B.errors(z, adj, own, x, SMALL, list(GROUPS))
    if what == "big": B.learner("tuned"); return label, what, B.errors(z, adj, own, x, BIG, all_)
    if what == "graph": return label, what, graph(x, z, adj, own)
    if what.startswith("read "): return label, what, readers(v[what.split()[1]], own)
    if what == "beside": return label, what, readers(np.column_stack((views(U.file_of(*C10, 66 + int(label.split("|")[1])))["both"], x)), own)
    if what == "shared": return label, what, shared(v)


def measure(part, procs):
    t = time.time(); C = codes(part); z, _, own = truth()
    for f in C.values(): d = np.load(f, allow_pickle=True); assert np.allclose(d["z_content"], z, atol=1e-5) and np.allclose(d["z_own"], own, atol=1e-5) and np.isfinite(views(f)["both"]).all(), f"{f}: other people or a bad code"
    whats = [f"average {h}" for h in HOW] + ["small", "big", "graph", "shared", "read both"]; J = []
    for k, f in C.items(): w = whats if k.startswith("contrastive 10|") else ["average both", "small", "big", "shared"] if part == "ref" else whats + ["with truth", "beside", "read T1", "read FLAIR"]; J += [(k, f, q) for q in w]
    only, out = os.environ.get("ONLY"), H / f"measure_{part.replace(':', '_')}.json"; R = json.loads(out.read_text()) if only else {}
    if only: J = [j for j in J if j[2] == only]; R.pop(only, None)
    for k, w, r in Parallel(n_jobs=procs)(delayed(job)(*j) for j in sorted(J, key=lambda j: "average" not in j[2] and j[2] != "with truth")): R.setdefault(w, {})[k] = r
    if part == "ref" and not only:  # gate P: the saved estimates of quick check U2 repeat
        z, adj, own = truth(); old = json.loads((U.H / "u2_1000.json").read_text()); gap = 0
        for c, kind in ((("contrastive", 10, 70), "tuned"), (("second", 128, 167), "fixed")): B.learner(kind); gap = max(gap, np.abs(np.array(B.errors(z, adj, own, views(U.file_of(*c))["both"], range(10, 30), [np.arange(len(z))])) - old[f"{c[0]}{c[1]}_s{c[2]} / {kind}"]).max())
        R["gate P"] = float(gap)
    out.write_text(json.dumps(R)); print(f"{part}: {len(C)} codes, {len(J)} measures, {time.time() - t:.0f} s")


def draws(a, b, stat, rng, n=10000):
    """Resamples codes and studies; stat of the wide codes' block and the reference's block (codes x studies)."""
    S = a.shape[1]; out = np.empty(n)
    for i in range(n): s = rng.integers(0, S, S); out[i] = stat(a[rng.integers(0, len(a), len(a))][:, s], b[rng.integers(0, len(b), len(b))][:, s])
    return tuple(map(float, np.percentile(out, [2.5, 97.5])))


GAP, RATIO = (lambda a, b: a.mean() - b.mean()), (lambda a, b: np.sqrt((a ** 2).mean(1)).mean() / np.sqrt((b ** 2).mean(1)).mean())


def rule1(best): n = int(sum(v >= .40 for v in best)); return "holds it" if n >= len(best) - 1 else "misses it" if n <= 1 else "not settled"
def rule2(g): return "caught up" if g[2] < HALF else "still behind" if g[0] >= HALF and g[1] > 0 else "partly"
def rule3(r): return "as easy" if r[0] < 1.10 and r[2] < 1.25 else "harder" if r[0] >= 1.25 and r[1] > 1 else "not decided"
def rule4(t1, flair): return "the one-scan lead is gone" if t1 == flair == "caught up" else "the lead stays" if t1 == flair == "still behind" else "partly"


def reading(r1, r2, r3, trained, reader=True, adjusts=True):
    if not (reader and adjusts): return "NOT READ: " + " and ".join(["the reader does not cope (gate R)"] * (not reader) + ["the adjustment does not cope (gate S)"] * (not adjusts))
    if (r1, r2, r3) == ("holds it", "caught up", "as easy"): return "IT ONLY NEEDED WIDTH"
    if (r1, r2, r3) == ("holds it", "caught up", "harder"): return "SAME CONTENT, HARDER TO USE"
    if (r1, r2) == ("misses it", "still behind"): return "STILL MISSES IT" if trained else "NOT A FAIR TEST: this autoencoder did not use its units"
    return "MIXED: the numbers, with no claim"


def rule(part):
    info = json.loads((H / "sets.json").read_text())[part]; M, F = (json.loads((H / f"measure_{p.replace(':', '_')}.json").read_text()) for p in (part, "ref")); rng = np.random.default_rng(306)
    arr = lambda D, w, n: np.array([v for k, v in D[w].items() if k.split("|")[0] == n]); mine, ref = (lambda w: arr(M, w, part)), (lambda w: arr(F, w, "contrastive 10")); say = lambda g, s="+.3f": f"{g[0]:{s}} [{g[1]:{s}}, {g[2]:{s}}]"
    best = lambda w: np.array([np.maximum(v["kernel"], v["line"]) for v in M[w].values()]); names = ["brain", "ventricle", "burden", "thickness", "temporal", "left-right", "sulcal"]; k = len(M["read both"]); L = [f"Stage 306, set {part}: {k} autoencoder codes of {info['units']} units a scan ({info['note']})", ""]
    rep = [json.loads(Path(f).read_text())["history"][-1]["loss"] for f in info["reports"]]; T = COMPONENTS.get(info["units"]); trained = None
    if rep and T: loss = np.array([[r["t1"], r["flair"]] for r in rep]); trained = bool((loss.mean(0) <= T).all()); L.append(f"Gate T, trained enough: {'passes' if trained else 'FAILS'}. Rebuilding error x1e4, T1 / FLAIR: {loss.mean(0)[0]*1e4:.1f} / {loss.mean(0)[1]*1e4:.1f} (runs {', '.join(f'{a*1e4:.1f}/{b*1e4:.1f}' for a, b in loss)}); principal components {T[0]*1e4:.1f} / {T[1]*1e4:.1f}")
    else: L.append("Gate T, trained enough: no training reports for this set")
    b = min(max(v["kernel"][BURDEN], v["line"][BURDEN]) for v in M["beside"].values()); reader = b >= .40; L.append(f"Gate R, the reader copes: {'passes' if reader else 'FAILS'}. Burden read with a contrastive code beside: lowest {b:.2f}")
    s = float(mine("with truth").mean()); adjusts = abs(s) <= .03; L.append(f"Gate S, the adjustment copes: {'passes' if adjusts else 'FAILS'}. Average bias with the true factors added: {s:+.3f}"); repeats = F["gate P"] <= 1e-4; L.append(f"Gate P, the scorer repeats: {'passes' if repeats else 'FAILS'} (largest difference {F['gate P']:.1e})"); L.append("")
    o = best("read both")[:, BURDEN]; r1 = rule1(o); L.append(f"Rule 1, lesion burden's own part, both scans: {', '.join(f'{x:.2f}' for x in o)}: {r1.upper()}")
    g = {h: (float(mine(f'average {h}').mean() - ref(f'average {h}').mean()), *draws(mine(f"average {h}"), ref(f"average {h}"), GAP, rng)) for h in HOW}; r2 = rule2(g["both"]); L.append(f"Rule 2, average bias, both scans: {mine('average both').mean():.3f} against {ref('average both').mean():.3f}, gap {say(g['both'])}: {r2.upper()}")
    a, c = mine("small"), ref("small"); r = (float(RATIO(a, c)), *draws(a, c, RATIO, rng)); r3 = rule3(r); L.append(f"Rule 3, one study's error, 250 people: {np.sqrt((a**2).mean(1)).mean():.3f} against {np.sqrt((c**2).mean(1)).mean():.3f}, ratio {say(r, '.2f')}: {r3.upper()}")
    r4 = [rule2(g[h]) for h in HOW[1:]]; L.append(f"Rule 4, one scan: T1 {mine('average T1').mean():.3f} against {ref('average T1').mean():.3f}, gap {say(g['T1'])} ({r4[0]}); FLAIR {mine('average FLAIR').mean():.3f} against {ref('average FLAIR').mean():.3f}, gap {say(g['FLAIR'])} ({r4[1]}): {rule4(*r4).upper()}")
    L += ["", "READING: " + (reading(r1, r2, r3, trained, reader, adjusts) if repeats else "NOT READ: the scorer does not repeat (gate P)"), "", "Described, no rule"]
    for w, t in (("read both", "both scans"), ("read T1", "T1"), ("read FLAIR", "FLAIR")): L.append(f"  own parts, {t} (better reader, median): " + ", ".join(f"{n} {x:.2f}" for n, x in zip(names, np.median(best(w), 0))) + f"; codes with no own-part direction below .40 (kernel): {sum(min(v['directions']) >= .4 for v in M[w].values())} of {k}")
    e = lambda q: np.sqrt((q ** 2).mean(1)).mean(); L.append(f"  one study's error, 1,000 people: {e(mine('big')):.3f} against {e(ref('big')):.3f}; graph F1, 50 studies: {mine('graph').mean():.3f} against {ref('graph').mean():.3f}; spread the other scan's code predicts: {mine('shared').mean():.2f} against {ref('shared').mean():.2f}")
    for n in REFS:
        if n != "contrastive 10": q = arr(F, "average both", n); g2 = (float(q.mean() - ref("average both").mean()), *draws(q, ref("average both"), GAP, rng, 4000)); q3 = arr(F, "small", n); L.append(f"  {n}: average bias {q.mean():.3f}, gap {say(g2)}; one study's error {e(q3):.3f}, ratio {RATIO(q3, c):.2f}; spread the other scan predicts {arr(F, 'shared', n).mean():.2f}")
    print("\n".join(L)); (H / f"rules_{part.replace(':', '_')}.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "rule": rule(sys.argv[2])
    else: [measure(p, int(sys.argv[2])) for p in sys.argv[3:]]
