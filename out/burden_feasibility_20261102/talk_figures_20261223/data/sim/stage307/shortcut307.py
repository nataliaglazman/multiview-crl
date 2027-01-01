"""Stage 307 (rules in NOTES.md, written first): what does a shortcut cost a treatment-effect estimate? Saved codes only, no training.
    python shortcut307.py read PROCS      own parts, unread shares, matching (gate 3)
    python shortcut307.py gates PROCS     gates 1, 2 and 4
    python shortcut307.py made_up PROCS   gate 5
    python shortcut307.py run PROCS PART  the studies: main (the rules), seven, one, scan (described); needs the gates to have passed
    python shortcut307.py rule            the rules, from the saved files"""
import json, os, re, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
H = Path(__file__).resolve().parent; C = H.parent / "codes"; OLD = Path("/private/tmp/claude-502/s/794991359170/scratchpad/work/rules/sim")
sys.path[:0] = ["/Users/nataliaglazman/Desktop/PhD/projects/multiview-crl", str(OLD / "codes/stage96")]
NAMES = ("brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"); SIX, SEVEN = (0, 1, 3, 4, 5, 6), tuple(range(7)); HOW = ("T1", "FLAIR", "both")
P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield"; Q = "_abl_codebatch_predict1"; old = lambda s: "" if s == 42 else f"_s{s}"
RANDOM = {**{f"random{w}_s{s}": f"{P}{Q}_c{w}_20k{old(s)}.npz" for w in (12, 14, 16) for s in (42, 3, 4)}, **{f"random13_s{s}": f"{P}{Q}_c13_20k_a100_s{s}.npz" for s in range(46, 56)}}
FIXED = {f"fixed10_s{s}": f"{P}_fixedpos{Q}_c10_20k_a100_s{s}.npz" for s in (*range(36, 41), *range(66, 76))}
WIDER = {**{f"wider{w}_s{s}": f"{P}_fixedpos{Q}_c{w}_20k{old(s)}.npz" for w in (12, 16) for s in (42, 3, 4)}, **{f"wider16_s{s}": f"{P}_fixedpos{Q}_c16_20k_a100_s{s}.npz" for s in range(76, 81)}}
FILES = {**RANDOM, **FIXED, **WIDER}; T, FEW = range(100), range(20)


def load(name):
    d = np.load(C / FILES[name], allow_pickle=True); a, b = (np.asarray(d[k], float) for k in ("emb_view1", "emb_view2"))
    return np.asarray(d["z_content"], float), np.asarray(d["z_own"], float), {"T1": a, "FLAIR": b, "both": np.column_stack((a, b))}


def study(z, cols, t):
    from eval.causal.tabular_scm import simulate_tabular
    return simulate_tabular(z[:, list(cols)], seed=t, effect=1.0, heterogeneity=0.0, confounding=1.0, overlap=0.1)


def score(z, cols, t):
    """What the scans must tell about this study: its image score, the seeded signs times the standardised factors."""
    m = study(z, cols, t); w = m.covariates; return m.mu0 - 0.5 * w[:, 2] - (w[:, 0] + w[:, 1]) / np.sqrt(3.2)


def error(z, cols, t, code, given=()):
    """Estimate minus truth: the benchmark's own steps, with true factors (`given`) beside the covariates if asked."""
    from eval.causal.effect_estimation import estimate_ate, make_folds
    m = study(z, cols, t); x = [m.covariates, z[:, list(given)]] + ([] if code is None else [code])
    return estimate_ate(m.treatment, m.outcome, np.column_stack(x), make_folds(m.treatment, 5, 0), learner="rbf", clip=0.025, seed=0, tabular_width=3 + len(given))["ate"] - m.ate


def reader(x, y):
    """Stage 96's kernel reader for many targets, each with its own penalty and width: as GridSearchCV(KernelRidge) on one target at a time. Returns R2."""
    import nonlinear_complete as NC, own_directions as O
    from sklearn.model_selection import KFold
    x, y = O.standardized(x), O.standardized(y); d = np.maximum((x**2).sum(1)[:, None] + (x**2).sum(1) - 2 * x @ x.T, 0); A, G = NC.GRID["alpha"], NC.GRID["gamma"]; p = np.empty_like(y)
    for tr, te in O.FOLDS.split(x):
        s = np.zeros((len(A), len(G), y.shape[1])); yt = y[tr]
        for j, g in enumerate(G):
            k = np.exp(-g * d[np.ix_(tr, tr)])
            for a, b in KFold(3).split(tr):
                lam, v = np.linalg.eigh(k[np.ix_(a, a)]); c = v.T @ yt[a]; kv = k[np.ix_(b, a)] @ v; tot = ((yt[b] - yt[b].mean(0)) ** 2).sum(0)
                for i, al in enumerate(A): s[i, j] += 1 - ((yt[b] - kv @ (c / (lam + al)[:, None])) ** 2).sum(0) / tot
        best = s.reshape(-1, y.shape[1]).argmax(0)
        for j in np.unique(best % len(G)):
            lam, v = np.linalg.eigh(np.exp(-G[j] * d[np.ix_(tr, tr)])); c = v.T @ yt; kv = np.exp(-G[j] * d[np.ix_(te, tr)]) @ v
            for i in np.unique(best[best % len(G) == j] // len(G)):
                q = np.flatnonzero(best == i * len(G) + j); p[np.ix_(te, q)] = kv @ (c[:, q] / (lam + A[i])[:, None])
    return 1 - ((y - p) ** 2).mean(0) / y.var(0)


def own_parts(x, own):
    """Stage 96's reader as stages 116 and 304 used it: all seven own parts with one penalty and width."""
    import nonlinear_complete as NC, own_directions as O
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, cross_val_predict
    own = O.standardized(own); p = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), NC.GRID, cv=3), O.standardized(x), own, cv=O.FOLDS)
    return (1 - np.mean((own - p) ** 2, 0) / own.var(0)).tolist(), float(NC.spectrum(own, p)[-1])


def matching(a, b):
    """Share of the 1,000 people whose nearest code in the other scan is their own."""
    f = lambda x: (lambda s: s / np.linalg.norm(s, axis=1, keepdims=True))((x - x.mean(0)) / x.std(0)); s = f(a) @ f(b).T; i = np.arange(len(a))
    return float(((s.argmax(1) == i).mean() + (s.argmax(0) == i).mean()) / 2)


def targets(z):
    return np.column_stack([score(z, SIX, t) for t in T] + [score(z, SEVEN, t) for t in T] + [z[:, j] for j in SEVEN])


def read_one(name, h):
    z, own, x = load(name); o, w = own_parts(x[h], own); r = reader(x[h], targets(z)); out = {"own": o, "weakest": w, "six": (1 - r[:100]).tolist(), "seven": (1 - r[100:200]).tolist(), "factor": (1 - r[200:]).tolist()}
    if h == "both": out["matching"] = matching(x["T1"], x["FLAIR"])
    return name, h, out


def read(procs):
    t = time.time(); R = {n: {} for n in FILES}
    for n, h, o in Parallel(n_jobs=procs)(delayed(read_one)(n, h) for h in ("both", "T1", "FLAIR") for n in FILES): R[n][h] = o
    (H / "read.json").write_text(json.dumps(R)); s116 = json.loads((H / "prior116.json").read_text()); gap = []
    for n in (*RANDOM, *FIXED):
        w, s = re.match(r"\w+?(\d+)_s(\d+)", n).groups(); k = [v for g, v in s116.items() if g in (f"drawn{w}_s{s}", f"main{w}_s{s}")]; assert len(k) == 1, (n, len(k))
        gap += [abs(R[n][h]["weakest"] - k[0][h]["kernel"][0]) for h in ("T1", "FLAIR")]
    print(f"read {len(FILES)} codes in {time.time() - t:.0f} s; gate 3: largest gap to stage 116 {max(gap):.1e} over {len(gap)} code-scans: {'passes' if max(gap) <= 1e-3 and len(gap) == 68 else 'FAILS'}")


def gates(procs):
    L = []; first = None; same = True
    for n in (*RANDOM, *FIXED):
        d = np.load(C / FILES[n], allow_pickle=True); k = (d["z_content"], d["z_own"], d["causal_adj"]); first = first or k; same &= all(np.array_equal(a, b) for a, b in zip(k, first))
    L.append(f"gate 1: {len(RANDOM)} + {len(FIXED)} files, same people, factors, own parts and graph: {'passes' if same and (len(RANDOM), len(FIXED)) == (19, 15) else 'FAILS'}")
    e = json.loads((OLD / "effects.json").read_text())["error"]
    def g2(s): z, _, x = load(f"fixed10_s{s}"); return max(abs(error(z, SEVEN, t, x["both"]) - e[f"contrastive10_s{s} / both"][t]) for t in range(10))
    w = max(Parallel(n_jobs=procs)(delayed(g2)(s) for s in range(66, 76))); L.append(f"gate 2: largest difference from 100 saved estimates {w:.1e}: {'passes' if w <= 1e-5 else 'FAILS'}")
    z = load("fixed10_s66")[0]; c = lambda cols, given: np.mean(Parallel(n_jobs=procs)(delayed(error)(z, cols, t, None, given) for t in T)); o, p = c(SIX, SIX), c(SIX, ())
    L.append(f"gate 4: six factors, 100 studies: bias with the true factors {o:+.3f}, with nothing from the scans {p:+.3f}: {'passes' if abs(o) <= .03 and p >= .30 else 'FAILS'}")
    import nonlinear_complete as NC, own_directions as O
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, cross_val_predict
    x = load("fixed10_s66")[2]["both"]; y = np.column_stack([score(z, SIX, 0), score(z, SEVEN, 1), z[:, 6]]); r = reader(x, y); y = O.standardized(y)
    s = [1 - np.mean((y[:, j] - cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), NC.GRID, cv=3), O.standardized(x), y[:, j], cv=O.FOLDS)) ** 2) / y[:, j].var() for j in range(3)]
    L.append(f"reader check: my fast reader against scikit-learn's, three targets: largest difference {np.abs(r - s).max():.1e}: {'passes' if np.abs(r - s).max() <= 1e-6 else 'FAILS'}")
    print("\n".join(L)); (H / "gates.txt").write_text("\n".join(L) + "\n")


def draws(rng, nr, nf, nt, n=10000):
    return [(rng.integers(0, nr, nr), rng.integers(0, nf, nf), rng.integers(0, nt, nt)) for _ in range(n)]


def judge(own_r, own_f, e_r, e_f, u_r, u_f, nothing, g_r, g_f, say=print):
    """The four rules. own: codes x factors. e, u, g: codes x studies (errors, unread shares, errors with the named factors given)."""
    rng = np.random.default_rng(307); D = draws(rng, len(e_r), len(e_f), e_r.shape[1]); ci = lambda v: np.percentile(v, [2.5, 97.5], axis=0); f = lambda x, lo, hi: f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    d = own_f.mean(0) - own_r.mean(0); lo, hi = ci(np.array([own_f[j].mean(0) - own_r[i].mean(0) for i, j, _ in D])); less = [k for k in SIX if d[k] >= .10 and lo[k] > 0]
    for k in SEVEN: say(f"  {NAMES[k]:10s} own part fixed {own_f[:, k].mean():.2f}, random {own_r[:, k].mean():.2f}; lower by {f(d[k], lo[k], hi[k])}{'  HELD LESS' if k in less else '  (not in the rule)' if k == 2 else ''}")
    r1 = "several" if len(less) > 1 else "one" if less else "none"; say(f"R1: {r1}{': ' + ', '.join(NAMES[k] for k in less) if less else ''}")
    G = e_r.mean() - e_f.mean(); g = np.array([e_r[np.ix_(i, s)].mean() - e_f[np.ix_(j, s)].mean() for i, j, s in D]); r2 = G >= .02 and ci(g)[0] > 0; say(f"R2: bias random {e_r.mean():.3f}, fixed {e_f.mean():.3f}; G = {f(G, *ci(g))}: {'passes' if r2 else 'does not pass'}")
    pr = nothing.mean(); p0 = pr * (u_r.mean() - u_f.mean()); p = np.array([nothing[s].mean() * (u_r[np.ix_(i, s)].mean() - u_f[np.ix_(j, s)].mean()) for i, j, s in D]); lo3, hi3 = ci(g - p)
    r3 = "passes" if -.02 < lo3 and hi3 < .02 else "costs more than the rule" if lo3 > .02 else "costs less than the rule" if hi3 < -.02 else "unresolved"
    say(f"R3: price {pr:.3f}, unread share random {u_r.mean():.3f}, fixed {u_f.mean():.3f}; predicted {f(p0, *ci(p))}; observed minus predicted {f(G - p0, lo3, hi3)}: {r3}")
    if less:
        g4 = np.array([g_r[np.ix_(i, s)].mean() - g_f[np.ix_(j, s)].mean() for i, j, s in D]); lo4, hi4 = ci(g4); r4 = "passes" if -.02 < lo4 and hi4 < .02 else "does not pass"; say(f"R4: with {', '.join(NAMES[k] for k in less)} given, bias random {g_r.mean():.3f}, fixed {g_f.mean():.3f}; G = {f(g_r.mean() - g_f.mean(), lo4, hi4)}: {r4}")
    else: r4 = "not read"
    v = "NO CLEAR COST" if not r2 else "IT COSTS, BUT NOT BY THE RULE" if r3 != "passes" else "SOMETHING ELSE ALSO COSTS" if r4 != "passes" else f"THE SHORTCUT COSTS, AND THE RULE PRICES IT ({r1})"; say("Verdict: " + v); return [r1, less, bool(r2), r3, r4, v]


def held_less(own_r, own_f):
    rng = np.random.default_rng(307); D = draws(rng, len(own_r), len(own_f), 100); d = own_f.mean(0) - own_r.mean(0); lo = np.percentile([own_f[j].mean(0) - own_r[i].mean(0) for i, j, _ in D], 2.5, axis=0)
    return [k for k in SIX if d[k] >= .10 and lo[k] > 0]


def fake(z, own, hold, seed, place):
    """A made-up code: the true factors, each blurred so that about `hold` of its own part can be read, mixed into units, seen twice with a little noise."""
    r = np.random.default_rng([307, seed]); s = (z - z.mean(0)) / z.std(0); u = (own - own.mean(0)) / own.std(0); o = np.array([abs(np.polyfit(u[:, k], s[:, k], 1)[0]) for k in SEVEN])
    h = np.clip(np.asarray(hold) + r.normal(0, .02, 7), .05, .995); s = s + r.standard_normal(s.shape) * o * np.sqrt((1 - h) / h)
    if place: s = np.column_stack((s, r.standard_normal((len(s), 3))))
    m = s @ r.standard_normal((s.shape[1], 13 if place else 10)); m /= m.std(); return np.column_stack((m + .05 * r.standard_normal(m.shape), m + .05 * r.standard_normal(m.shape)))


def fake_one(hold, seed, place):
    z, own, _ = load("fixed10_s66"); x = fake(z, own, hold, seed, place); o, _ = own_parts(x, own); u = 1 - reader(x, np.column_stack([score(z, SIX, t) for t in T])); return o, u, [error(z, SIX, t, x) for t in T]


def fake_given(hold, seed, place, given):
    z, own, _ = load("fixed10_s66"); x = fake(z, own, hold, seed, place); return [error(z, SIX, t, x, given) for t in T]


def made_up(procs):
    t0 = time.time(); z = load("fixed10_s66")[0]; good = [.97, .89, .67, .87, .93, .95, .86]; bad = [.97, .89, .67, .70, .93, .95, .50]; L = []; say = lambda s: (L.append(s), print(s, flush=True)); par = Parallel(n_jobs=procs)
    nothing = np.array(par(delayed(error)(z, SIX, t, None) for t in T)); F = par(delayed(fake_one)(good, 1000 + i, False) for i in range(15)); W = {"loses two": par(delayed(fake_one)(bad, i, True) for i in range(19)), "alike": par(delayed(fake_one)(good, 500 + i, True) for i in range(19))}
    a = lambda R, k: np.array([r[k] for r in R]); V = {}
    for w, R in W.items():
        less = held_less(a(R, 0), a(F, 0)); g_r = g_f = None
        if less: h, s0 = (bad, 0) if w == "loses two" else (good, 500); g_r, g_f = (np.array(par(delayed(fake_given)(q, i, pl, less) for i in ii)) for q, ii, pl in ((h, range(s0, s0 + 19), True), (good, range(1000, 1015), False)))
        say(f"\nMade-up codes: {w}"); V[w] = judge(a(R, 0), a(F, 0), a(R, 2), a(F, 2), a(R, 1), a(F, 1), nothing, g_r, g_f, say)
        if w == "loses two": say("\nMade-up codes: loses two, unread share wrong by .04 of bias"); V["wrong"] = judge(a(R, 0), a(F, 0), a(R, 2), a(F, 2), a(R, 1) + .04 / nothing.mean(), a(F, 1), nothing, g_r, g_f, lambda s: say(s) if s[:2] == "R3" else None)
    ok = V["loses two"][0] == "several" and V["loses two"][2] and V["loses two"][3] == V["loses two"][4] == "passes" and V["alike"][0] == "none" and not V["alike"][2] and V["wrong"][3] != "passes"
    say(f"\ngate 5: {'passes' if ok else 'FAILS'} ({time.time() - t0:.0f} s)"); (H / "made_up.txt").write_text("\n".join(L) + "\n")


def run_one(name, part, less):
    z, _, x = load(name); b = x["both"]
    if part == "six": return name, part, [error(z, SIX, t, b) for t in T]
    if part == "given": return name, part, [error(z, SIX, t, b, less) for t in T]
    if part == "seven": return name, part, [error(z, SEVEN, t, b) for t in T]
    if part == "one": return name, part, [[error(z, (j,), t, b) for t in FEW] for j in SEVEN]
    return name, part, [[error(z, c, t, x[h]) for t in FEW] for h in ("T1", "FLAIR") for c in (SIX, SEVEN)]  # "scan"


def run(procs, part):
    """main: what the rules need. seven, one, scan: described only. Parts do not depend on each other."""
    assert "FAILS" not in (H / "gates.txt").read_text() + (H / "made_up.txt").read_text(), "a gate failed"
    t0 = time.time(); R = json.loads((H / "read.json").read_text()); o = lambda g: np.array([R[n]["both"]["own"] for n in g]); less = held_less(o(RANDOM), o(FIXED)); z = load("fixed10_s66")[0]; par = Parallel(n_jobs=procs); both = (*RANDOM, *FIXED)
    jobs = {"main": [(n, p) for p in ("six", "given") for n in both if p != "given" or less], "seven": [(n, "seven") for n in both] + [(n, "six") for n in WIDER], "one": [(n, "one") for n in both], "scan": [(n, "scan") for n in both]}[part]; E = {"less": less}
    for n, p, v in par(delayed(run_one)(n, p, less) for n, p in jobs): E.setdefault(p, {})[n] = v
    ctl = lambda cols, given, tt: par(delayed(error)(z, cols, t, None, given) for t in tt)
    E["control"] = {"main": lambda: {"six nothing": ctl(SIX, (), T), "six true": ctl(SIX, SIX, T)}, "seven": lambda: {"seven nothing": ctl(SEVEN, (), T), "seven true": ctl(SEVEN, SEVEN, T)}, "one": lambda: {"one nothing": [ctl((j,), (), FEW) for j in SEVEN], "one true": [ctl((j,), (j,), FEW) for j in SEVEN]}, "scan": dict}[part]()
    (H / f"effects_{part}.json").write_text(json.dumps(E)); print(f"{part}: {len(jobs)} jobs in {time.time() - t0:.0f} s")


def rule():
    R = json.loads((H / "read.json").read_text()); E = {"control": {}}; L = []
    for p in ("main", "seven", "one", "scan"):
        for k, v in (json.loads(f.read_text()) if (f := H / f"effects_{p}.json").exists() else {}).items(): E[k] = {**E.get(k, {}), **v} if isinstance(v, dict) else v
    done = all((H / f"effects_{p}.json").exists() for p in ("main", "seven", "one", "scan")); say = lambda s: (L.append(s), print(s)); a = lambda D, g, *k: np.array([(lambda v: [v := v[i] for i in k][-1] if k else v)(D[n]) for n in g]); c = {k: np.array(v) for k, v in E["control"].items()}
    say("Six factors drive treatment and outcome; both scans; 19 random-place codes against 15 fixed-place codes; 100 studies"); V = judge(a(R, RANDOM, "both", "own"), a(R, FIXED, "both", "own"), a(E["six"], RANDOM), a(E["six"], FIXED), a(R, RANDOM, "both", "six"), a(R, FIXED, "both", "six"), c["six nothing"], *((a(E["given"], g) for g in (RANDOM, FIXED)) if E["less"] else (None, None)), say)
    (H / "verdict.json").write_text(json.dumps(V))
    if not done: return print("(the described parts are not all in yet)")
    say(f"\nDescribed. Controls: six factors, nothing {c['six nothing'].mean():.3f}, true factors {c['six true'].mean():+.3f}; seven factors, nothing {c['seven nothing'].mean():.3f}, true {c['seven true'].mean():+.3f}")
    rmse = lambda e: np.sqrt((e**2).mean(1)).mean()
    for p, u, w in (("six", "six", "six factors"), ("seven", "seven", "all seven")):
        for g, n in ((RANDOM, "random place"), (FIXED, "fixed place"), (WIDER, "fixed place, 12 and 16 units"))[: 3 if p == "six" else 2]:
            e, q = a(E[p], g), a(R, g, "both", u); b = e.mean(1); say(f"  {w:12s} {n:29s} {len(g):2d} codes: bias {b.mean():.3f} (codes {b.min():.3f} to {b.max():.3f}); price x unread share {c[p + ' nothing'].mean() * q.mean():.3f}; one study's error {rmse(e):.3f}")
    for k, (h, w) in enumerate((h, w) for h in ("T1", "FLAIR") for w in ("six factors", "all seven")):
        e = [np.array([E["scan"][n][k] for n in g]).mean() for g in (RANDOM, FIXED)]; say(f"  one scan, {h:5s} {w:12s} (20 studies): bias random {e[0]:.3f}, fixed {e[1]:.3f}; difference {e[0] - e[1]:+.3f}")
    say("  one factor at a time (20 studies): bias random / fixed, difference, and the difference the rule predicts")
    for j in SEVEN:
        e = [np.array([E["one"][n][j] for n in g]).mean() for g in (RANDOM, FIXED)]; q = [a(R, g, "both", "factor")[:, j].mean() for g in (RANDOM, FIXED)]; pr = c["one nothing"][j].mean(); say(f"    {NAMES[j]:10s} {e[0]:+.3f} / {e[1]:+.3f}, {e[0] - e[1]:+.3f}; rule {pr * (q[0] - q[1]):+.3f} (price {pr:.3f}, unread {q[0]:.2f} / {q[1]:.2f}); true factor {c['one true'][j].mean():+.3f}")
    for h in HOW: say(f"  own parts, {h:5s} " + "  ".join(f"{NAMES[j]} {a(R, FIXED, h, 'own')[:, j].mean():.2f} > {a(R, RANDOM, h, 'own')[:, j].mean():.2f}" for j in SEVEN) + f" | complete (weakest at .40 or more): fixed {(a(R, FIXED, h, 'weakest') >= .4).sum()} of 15, random {(a(R, RANDOM, h, 'weakest') >= .4).sum()} of 19, wider {(a(R, WIDER, h, 'weakest') >= .4).sum()} of 11")
    for g, n in ((RANDOM, "random"), (FIXED, "fixed"), (WIDER, "wider")): m = a(R, g, "both", "matching"); say(f"  people matched across scans, {n}: {m.mean():.3f} ({m.min():.3f} to {m.max():.3f})")
    for w in (12, 13, 14, 16): g = [n for n in RANDOM if n.startswith(f"random{w}_")]; say(f"  random place, {w} units, {len(g)} codes: bias {a(E['six'], g).mean():.3f}; sulcal {a(R, g, 'both', 'own')[:, 6].mean():.2f}, thickness {a(R, g, 'both', 'own')[:, 3].mean():.2f}, ventricle {a(R, g, 'both', 'own')[:, 1].mean():.2f}")
    b, q = np.concatenate([a(E["six"], g).mean(1) for g in (RANDOM, FIXED)]), np.concatenate([a(R, g, "both", "six").mean(1) for g in (RANDOM, FIXED)]); say(f"  over the 34 codes, bias against unread share: correlation {np.corrcoef(b, q)[0, 1]:.2f}")
    (H / "rules.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    a = sys.argv; {"read": read, "gates": gates, "made_up": made_up, "run": run}[a[1]](int(a[2]), *a[3:]) if a[1] != "rule" else rule()
