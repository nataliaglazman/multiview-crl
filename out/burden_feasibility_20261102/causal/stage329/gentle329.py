"""Stage 329 (rules in causal/stage329/NOTES.md, written before this code or any result): does the contrastive code's lead in the main simulation hold with a gentler
adjustment? The paper's own estimator with a tenth of its penalties, and stage 323's adjustment on the same studies. Simulated people and saved codes only; nothing is trained.

  python gentle329.py measure OUT.json [PROCS]        # on the PC (run329.sh sets the paths)
  python gentle329.py rule OUT.json [--out TXT]
"""
import hashlib
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

CAUSAL = Path(__file__).resolve().parents[1]
WAYS323_SHA = "ea50b8780fe6"
KINDS = {"contrastive": ("ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100_s{}.npz", range(66, 76)),
         "autoencoder": ("ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c10_20k_a100_s{}.npz", range(66, 76)),
         "contrastive, 128 units": ("stage286/bundles/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c128_20k_s{}.npz", range(166, 171))}
PATTERNS, HOW = "64 main patterns", ("both", "T1", "FLAIR")
STUDIES, FEW = range(100), (range(200, 250), np.random.default_rng(306).permutation(1000).reshape(4, 250))  # the paper's studies; stage 306's small ones
GENTLE = 0.1
USUAL_OF = {"the paper's way": ("paper 1", "paper 0.1"), "ADNI's way": ("ADNI as now", "ADNI a tenth")}  # as usual, gentler
HALF, CHANGE, REPEAT, COPES, DRAWS = 0.025, 0.01, 1e-4, 0.02, 10000
NOW = {}  # what the forked workers read


# --- the codes and the studies ---------------------------------------------------------------------------------------


def people():
    """The factors, the graph and the own parts of the 1,000 simulated people, from the first contrastive code's file."""
    import eval.causal.tabular_benchmark as TB

    z, _, adjacency, _, _, own = TB.load_arms({"c": CAUSAL / KINDS["contrastive"][0].format(66)}, {}, "each", True)
    return z, adjacency, own


def views(kind, seed):
    """{T1, FLAIR, both: (people, units)} of one code; the people must be the same as in the first file."""
    import eval.causal.tabular_benchmark as TB

    if kind == PATTERNS:
        with np.load(CAUSAL / "stage306/prior/pca306_codes.npz") as d:
            out = {"T1": d["t1"][:, :64].astype(np.float64), "FLAIR": d["flair"][:, :64].astype(np.float64)}
    else:
        z, _, _, arms, _, own = TB.load_arms({"c": CAUSAL / KINDS[kind][0].format(seed)}, {}, "each", True)
        assert np.array_equal(z, NOW["people"][0]) and np.array_equal(own, NOW["people"][2]), (kind, seed, "other people")
        out = {h: arms[f"c / {h}"]["X"] for h in HOW[1:]}
    return {**out, "both": np.column_stack((out["T1"], out["FLAIR"]))}


def draw(rows, seeds):
    """The benchmark's simulated studies on these people (width304b.errors: the paper's settings)."""
    import eval.causal.tabular_benchmark as TB

    z, adjacency, own = NOW["people"]
    return [TB.simulate_tabular(z[rows], seed=t, effect=1.0, heterogeneity=0.0, confounding=1.0, overlap=0.1, image_adjacency=adjacency, own_noise=own[rows]) for t in seeds]


# --- the two ways to adjust ------------------------------------------------------------------------------------------


def paper(x, studies, light, settle=None):
    """The paper's estimate minus the truth, study by study, with every penalty times ``light`` (1: as it is). x: a code, or None for the three table columns alone.
    The usual one keeps the solver's own stopping point, so that it repeats the saved numbers. With a light penalty that point comes too early (one made-up study was
    off by .009), so the lighter one runs until its answer is settled (settle: do so with the usual penalty too; the tests use it)."""
    import eval.causal.effect_estimation as EE
    import eval.causal.tabular_benchmark as TB
    from sklearn.linear_model import LogisticRegression, Ridge

    before, out = (EE.LogisticRegression, EE.Ridge), []
    settled = {"tol": 1e-6} if light != 1 or settle else {}
    EE.LogisticRegression, EE.Ridge = lambda max_iter: LogisticRegression(C=1 / light, **{"max_iter": max_iter, **settled}), lambda alpha: Ridge(alpha=alpha * light)
    try:
        for m in studies:
            w = m.covariates
            columns = w if x is None else np.column_stack((w, x))
            out.append(TB.estimate_ate(m.treatment, m.outcome, columns, TB.make_folds(m.treatment, 5, 0), learner="rbf", clip=0.025, seed=0, tabular_width=w.shape[1])["ate"] - m.ate)
    finally:
        EE.LogisticRegression, EE.Ridge = before
    return out


def adni(x, studies):
    """Stage 323's adjustment, {way: the estimate minus the truth, study by study}. Treatment, outcome and the three table columns are read from the code (ways323.fold_fits: in the
    gentler ways all with the outcome's settings); the effect is the slope of what is left of the outcome on what is left of the treatment, beside what is left of the columns."""
    import code_to_code as T
    import ways323 as M

    k, n = len(studies), len(studies[0].treatment)
    a = np.hstack([np.stack([m.treatment for m in studies], -1), *(np.stack([m.covariates[:, j] for m in studies], -1) for j in range(3))]).astype(np.float64)
    y = np.stack([m.outcome for m in studies], -1)
    left = {way: (a.copy(), y.copy()) for way in M.WAYS}
    if x is not None:
        for h in T.fold_list(n):
            fit = np.setdiff1d(np.arange(n), h)
            _, got = M.fold_fits(*T.standardize(x[fit], x[h]), np.empty((len(fit), 0)), a[fit], np.hstack([y[fit]] * 4))
            for way in M.WAYS:
                left[way][0][h] -= got[way][0]
                left[way][1][h] -= got[way][1][:, :k]
    out = {}
    for way, (ra, ry) in left.items():
        out[way] = [float(np.linalg.lstsq(np.column_stack([ra[:, s::k], np.ones(n)]), ry[:, s], rcond=None)[0][0] - studies[s].ate) for s in range(k)]
    return out


# --- the measuring ---------------------------------------------------------------------------------------------------


def jobs():
    """(kind, seed, scans, people): the paper's 1,000 people for every code and way, stage 306's groups of 250 for both scans."""
    codes = [(k, s, h) for k in ("contrastive", "autoencoder") for s in KINDS[k][1] for h in HOW] + [(PATTERNS, 0, h) for h in HOW] + [("contrastive, 128 units", s, "both") for s in KINDS["contrastive, 128 units"][1]]
    checks = [(k, 0, "both") for k in ("true factors", "nothing", "shuffled")]
    return [(*c, 1000) for c in codes + checks] + [(*c, 250) for c in codes + checks if c[2] == "both"]


def one(job):
    from threadpoolctl import threadpool_limits

    kind, seed, how, size = job
    with threadpool_limits(limits=1):
        if kind == "nothing":
            x = None
        elif kind == "true factors":
            x = NOW["people"][0]
        elif kind == "shuffled":
            x = views("contrastive", 66)["both"]
            x = x[np.random.default_rng(329).permutation(len(x))]
        else:
            x = views(kind, seed)[how]
        out = {}
        for rows, studies in NOW["groups"][size]:
            part = None if x is None else x[rows]
            got = {f"paper {light:g}": paper(part, studies, light) for light in (1, GENTLE)} | {f"ADNI {way}": e for way, e in adni(part, studies).items()}
            for name, e in got.items():
                out.setdefault(name, []).extend(e)
    return job, out


def prepare():
    import ways323

    got = hashlib.sha256(Path(ways323.__file__).read_bytes()).hexdigest()[:12]
    if got != WAYS323_SHA:
        raise SystemExit(f"{ways323.__file__} is {got}, not the checked {WAYS323_SHA}")
    NOW["people"] = people()
    everyone = np.arange(len(NOW["people"][0]))
    NOW["groups"] = {1000: [(everyone, draw(everyone, STUDIES))], 250: [(g, draw(g, FEW[0])) for g in FEW[1]]}


def measure(out, procs=4):
    t0 = time.time()
    prepare()
    got = {}
    with multiprocessing.get_context("fork").Pool(procs) as pool:
        for (kind, seed, how, size), errors in pool.imap_unordered(one, jobs(), chunksize=1):
            for name, e in errors.items():
                got.setdefault(f"{kind}; {how}; {size}; {name}", {})[str(seed)] = e
            print(f"[{time.time() - t0:5.0f} s] {kind} {seed} {how} {size}", flush=True)
    old = {(k[0], str(k[2]), k[3]): e for k, e in json.loads((CAUSAL / "stage306/prior/headline.json").read_text()) if k[1] == 10}
    miss = max(float(np.abs(np.array(got[f"{kind}; {how}; 1000; paper 1"][s]) - np.array(e)).max()) for (kind, s, how), e in old.items())
    Path(out).write_text(json.dumps({"repeats": miss, "compared": len(old), "errors": got}))
    print(f"MEASURED {len(jobs())} jobs in {time.time() - t0:.0f} s; the saved estimates repeat within {miss:.1e}", flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def table(d, kind, how, size, name):
    """(codes, studies) errors."""
    rows = d["errors"][f"{kind}; {how}; {size}; {name}"]
    return np.array([rows[s] for s in sorted(rows, key=int)])


def resampled(arrays, stat, seed=329, n=DRAWS):
    """[value, low, high] of stat(arrays): the codes of each kind and the studies are drawn again, the studies alike for all; arrays of one kind (same first item) share their codes."""
    rng, kinds = np.random.default_rng(seed), {k: x.shape[0] for k, x in arrays}
    size, out = arrays[0][1].shape[1], np.empty(n)
    for i in range(n):
        s, codes = rng.integers(0, size, size), {k: rng.integers(0, m, m) for k, m in kinds.items()}
        out[i] = stat(*(x[codes[k]][:, s] for k, x in arrays))
    return [float(stat(*(x for _, x in arrays))), *(float(v) for v in np.percentile(out, [2.5, 97.5]))]


error = lambda x: np.sqrt((x**2).mean(1)).mean()  # one study's typical error, averaged over the codes


def word_lead(g):
    return "holds" if g[0] >= HALF and g[1] > 0 else "goes" if g[2] < HALF else "partly"


def word_change(c):
    return "less" if c[0] <= -CHANGE and c[2] < 0 else "more" if c[0] >= CHANGE and c[1] > 0 else "no clear change"


def word_cost(r):
    return "nothing" if r[0] < 1.10 and r[2] < 1.25 else "something" if r[0] >= 1.25 and r[1] > 1 else "not decided"


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, mean = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda *k: float(table(d, *k).mean())
    ok = d["repeats"] <= REPEAT and d["compared"] == 60
    lines = [f"Gate, the paper's way as usual against its {d['compared']} saved codes and scans, 100 studies each: within {max(d['repeats'], 1e-12):.1e}: " + ("PASSES" if ok else "FAILS, nothing is read")]
    copes = {}
    for way, names in USUAL_OF.items():
        true, off = {n: mean("true factors", "both", 1000, n) for n in names}, {n: mean("shuffled", "both", 1000, n) - mean("nothing", "both", 1000, n) for n in names}
        copes[way] = all(abs(v) <= COPES for v in (*true.values(), *off.values()))
        lines.append(f"Gates, {way}: average bias with the true factors {', '.join(f'{v:+.3f}' for v in true.values())} (usual, gentler); shuffled people minus the table alone {', '.join(f'{v:+.3f}' for v in off.values())}: "
                     + ("PASS" if copes[way] else "FAIL, this way is not read"))
    if ok:
        lines.append(f"\nRULE 1. Does the lead hold (line {HALF})? Average bias: autoencoder, contrastive, gap")
        for how in HOW:
            words = {}
            for way, names in USUAL_OF.items():
                for label, name in zip(("usual", "gentler"), names):
                    a, c = (table(d, k, how, 1000, name) for k in ("autoencoder", "contrastive"))
                    g = resampled([("a", a), ("c", c)], lambda x, y: x.mean() - y.mean())
                    if label == "gentler":
                        words[way] = word_lead(g) if copes[way] else "not read"
                    lines.append(f"  {how:5s} {way:16s} {label:8s} {a.mean():.3f}, {c.mean():.3f}, {s(g)}" + (f": {words[way]}" if label == "gentler" else ""))
            both = set(words.values())
            verdict = "a way of adjusting is not read" if "not read" in both else both.pop() if len(both) == 1 else "depends on the way of adjusting"
            lines.append(f"  {how:5s} {'THE LEAD: ' if how == 'both' else ''}{verdict.upper()}")
        lines.append("\nRULE 2. Does gentler leave less bias (both scans; size of the average bias, gentler minus usual)?")
        for way, (usual, gentler) in USUAL_OF.items():
            for kind in ("contrastive", "autoencoder"):
                x, y = (table(d, kind, "both", 1000, n) for n in (gentler, usual))
                c = resampled([("k", x), ("k", y)], lambda p, q: abs(p.mean()) - abs(q.mean()))
                lines.append(f"  {way:16s} {kind:12s} {y.mean():+.3f} to {x.mean():+.3f}, {s(c)}: {word_change(c).upper() if copes[way] else 'NOT READ'}")
        lines.append("\nRULE 3. What does it cost in precision (both scans; one study's typical error: usual, gentler, ratio)?")
        for size in (1000, 250):
            for way, (usual, gentler) in USUAL_OF.items():
                for kind in ("contrastive", "autoencoder"):
                    x, y = (table(d, kind, "both", size, n) for n in (gentler, usual))
                    r = resampled([("k", x), ("k", y)], lambda p, q: error(p) / error(q))
                    lines.append(f"  {size:4d} people {way:16s} {kind:12s} {error(y):.3f}, {error(x):.3f}, {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]: {word_cost(r).upper() if copes[way] else 'NOT READ'}")
        lines.append("\nShown beside, no word. Average bias (and one study's typical error), both scans")
        names = sorted({k.split("; ")[3] for k in d["errors"]}, key=["paper 1", "paper 0.1", "ADNI as now", "ADNI same settings", "ADNI a tenth", "ADNI a hundredth"].index)
        lines.append(" " * 38 + " ".join(f"{n:>19s}" for n in names))
        for size in (1000, 250):
            for kind in (*KINDS, PATTERNS, "true factors", "nothing", "shuffled"):
                lines.append(f"  {size:4d} people {kind:24s} " + " ".join(f"{mean(kind, 'both', size, n):+11.3f} ({error(table(d, kind, 'both', size, n)):.3f})" for n in names))
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return ok and all(copes.values())


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2], *(int(x) for x in sys.argv[3:4]))
    else:
        rule(sys.argv[2], sys.argv[4] if len(sys.argv) > 4 else None)
