"""Stage 348 (rules in causal/stage348/NOTES.md, written before this code): do two training runs of the same whole-brain model learn the same code? Contrastive against
autoencoder on ADNI at 2 mm and 1 mm, and stage 184's synthetic codes as a reference. Nothing is trained. Group results only: no subject ID, no per-person value.

  python stable348.py list main|late                        # the parts: TEST CODE WHICH      (late: those that need this stage's own exports)
  python stable348.py files main|late --adni DIR            # every code file is the named one, at the named step, same people in the same order
  python stable348.py same EXPORT SAVED                     # check 6: a CPU export against the saved GPU export
  python stable348.py agree OUT.npz --kind K --run I --adni DIR
  python stable348.py read OUT.npz --kind K --how T1|FLAIR|side INPUT_FLAGS
  python stable348.py join OUT.json --parts DIR --adni DIR --measures F
  python stable348.py rule OUT.json [--out TXT]
  python stable348.py synthetic OUT.json                    # on the PC
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

import seed_stability as S  # stage 222's copy, the same file as stage 184's

UNITS, TOP = 512, 100
GROUPS = {"1-20": (0, 20), "1-5": (0, 5), "6-10": (5, 10), "11-20": (10, 20), "21-50": (20, 50), "51-100": (50, 100)}
MAIN = "1-20"
VIEWS, READOUTS = S.VIEWS, S.READOUTS  # ("linear", "kernel")
DRAWS = 5  # sets of training people as large as the new set
R = "adni_n4_{mm}_codebatch_predict{p}_c512_20k_j{j}_{net}_s{s}"
SE, QE = (R.replace("{mm}", "96").replace("{p}", "0").replace("{j}", "1p5").replace("{net}", f"{n}_scanonly") for n in ("aeenc", "aerecon"))
R1, P1 = (R.replace("{mm}", "192").replace("{p}", "0").replace("{j}", "3").replace("{net}", f"{n}5_scanonly") for n in ("aeenc", "aerecon"))
BEST2, BEST1 = {42: 14000, 1: 12000, 2: 6000}, {42: 16000, 1: 10000, 2: 12000}
OLD, NEW = (42, 1, 2), (3, 4, 5)
FILES = {
    "Se": {42: "8f8d0ba8fc6c", 1: "f0a165c58f89", 2: "e36dc258eb2e"}, "Qe": {42: "803cb3936fd1", 1: "3fd67c278a25", 2: "09a1c980dd15"},
    "R1e": {42: "e8bf61fdcb94", 1: "6f381b40e77e", 2: "b732de19d0fd"}, "P1e": {42: "5cc6881228cb", 1: "87b7ac442339", 2: "a7bf4a680348"},
    "S": {42: "194d3592feae", 1: "67232d4cec30", 2: "2115dd4f7b21"}, "Qt": {42: "978b79797060", 1: "a2be1d542b2b", 2: "e9fee65fc283"},
    "R1": {42: "8692c5af8675", 1: "2a2a2f66e123", 2: "3a5f6d91ff55"}, "P1t": {42: "c4cc77fb4f26", 1: "5c6fc88bea08", 2: "114819a51d38"},
    "U1": {3: "1de1c18422ab", 4: "44a380c8221f", 5: "534a8a03e9ae"}, "E512": {42: "dbf2a3387249", 1: "7d00405e3524", 2: "815bf60d717c"},
    "c512": {42: "6b40c0768132", 1: "1a844c78b6bb", 2: "16a678be66f6"}}
RUNS = {**{k: tuple(v) for k, v in FILES.items()}, "R6": OLD + NEW, "P6": OLD + NEW, "U2": OLD, "X": OLD, "Y": OLD}
SHUFFLED = {"X": "Se", "Y": "Qe"}
LATE = ("R6", "P6", "U2")
NAMES = {"Se": "2 mm contrastive, end", "Qe": "2 mm autoencoder, end", "R1e": "1 mm contrastive, end", "P1e": "1 mm autoencoder, end", "S": "2 mm contrastive, its best step", "Qt": "2 mm autoencoder, same step",
         "R1": "1 mm contrastive, its best step", "P1t": "1 mm autoencoder, same step", "R6": "1 mm contrastive, end, six runs", "P6": "1 mm autoencoder, end, six runs", "U2": "2 mm untrained", "U1": "1 mm untrained",
         "E512": "stage 251 contrastive (check)", "c512": "stage 150 contrastive (check)", "X": "Se, people shuffled", "Y": "Qe, people shuffled"}
PAIRED = {"2 mm, end": ("Se", "Qe"), "1 mm, end": ("R1e", "P1e"), "2 mm, best step": ("S", "Qt"), "1 mm, best step": ("R1", "P1t"), "1 mm, end, six runs": ("R6", "P6")}
RULED = ("2 mm, end", "1 mm, end")
REPEAT = {"E512": 0.917144, "c512": 0.605422, "R1e": 0.968975, "R1": 0.973446}
MARGIN, TOL, NOISE, SAME = 0.03, 0.002, (-0.10, 0.03), 1e-6
READ = ("Se", "Qe", "R1e", "P1e", "S", "Qt", "R1", "P1t", "U1")
HOWS = ("T1", "FLAIR", "side")
SAVED = {k: ("stage328/parts" if k in ("R1", "P1t") else "stage344/parts", "stage339/parts" if k in ("R1", "P1t") else "stage344/parts") for k in READ if k != "U1"}


def parts(which):
    kinds = [k for k in RUNS if (k in LATE) == (which == "late")]
    return [("agree", k, str(i)) for k in kinds for i in RUNS[k]] + [("read", k, h) for k in (LATE if which == "late" else READ) for h in HOWS]


# --- the codes -------------------------------------------------------------------------------------------------------


def path(adni, kind, s):
    """(file, step) of one run's export."""
    a, own = Path(adni), Path(adni) / "stage348/exports"
    at = lambda folder, run, t, form="{}": (a / folder / f"{run.format(s=s)}_step{form.format(t)}.npz", t)
    if kind in SHUFFLED:
        return path(adni, SHUFFLED[kind], s)
    if kind in ("R6", "P6"):
        return path(adni, {"R6": "R1e", "P6": "P1e"}[kind], s) if s in OLD else (own / f"{(R1 if kind == 'R6' else P1).format(s=s)}_step20000.npz", 20000)
    return {"Se": lambda: at("stage333/exports", SE, 20000), "S": lambda: at("stage333/exports", SE, BEST2[s], "{:05d}"),
            "Qe": lambda: at("stage344/exports", QE, 20000), "Qt": lambda: at("stage344/exports", QE, BEST2[s], "{:05d}"),
            "R1e": lambda: (a / "stage276/exports" / f"{R1.format(s=s)}_step20k.npz", 20000), "P1e": lambda: at("stage344/exports", P1, 20000),
            "R1": lambda: (a / "stage290/exports" / f"{R1.format(s=s)}_step{BEST1[s] // 1000}k.npz", BEST1[s]), "P1t": lambda: at("stage313/exports", P1, BEST1[s]),
            "U1": lambda: (a / "stage338/exports" / f"{R1.format(s=s)}_untrained.npz", 0), "U2": lambda: (own / f"{SE.format(s=s)}_untrained.npz", 0),
            "E512": lambda: (a / "stage251/exports" / f"adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{s}.npz", 20000),
            "c512": lambda: (a / "stage150/c512/exports" / f"adni_n4_96_codebatch_predict1_c512_20k_j3_s{s}.npz", 20000)}[kind]()


def load(adni, kind):
    """{run: (2, people, units)} over training, validation and test people in the exports' order; their number trained on; (training IDs, new IDs)."""
    out, ids = {}, None
    for s in RUNS[kind]:
        f, step = path(adni, kind, s)
        with np.load(f) as d:
            these = d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str)
            code = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1).astype(np.float64)
            assert int(json.loads(str(d["meta"]))["step"]) == step and code.shape == (2, len(these[0]) + len(these[1]), UNITS) and np.isfinite(code).all(), (kind, s, code.shape)
        ids = ids or these
        assert all(np.array_equal(x, y) for x, y in zip(ids, these)), f"{kind}, run {s}: other people, or another order"
        out[s] = code
    return out, len(ids[0]), ids


def files_cmd(a):
    first = None
    for kind in RUNS:
        if (kind in LATE) != (a.which == "late"):
            continue
        for s in RUNS[kind]:
            f, step = path(a.adni, kind, s)
            got = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
            if kind in FILES and got != FILES[kind][s]:
                raise SystemExit(f"{kind}, run {s}: {f.name} is {got}, not the checked {FILES[kind][s]}")
            print(f"FILE {kind} run {s} step {step} {got}", flush=True)
        ids = load(a.adni, kind)[2]
        first = first or load(a.adni, "Se")[2]
        assert all(np.array_equal(x, y) for x, y in zip(ids, first)), f"{kind}: other people, or another order"
    print(f"FILES the same {len(first[0])} training and {len(first[1])} new people in every file", flush=True)


def same_cmd(a):
    with np.load(a.new) as x, np.load(a.saved) as y:
        low = 1.0
        for part in ("code_train", "code_val", "code_test"):
            for v in (0, 1):
                p, q = (d[part][v].astype(np.float64) for d in (x, y))
                live = q.std(0) > 1e-6 * q.std(0).max()
                p, q = p[:, live] - p[:, live].mean(0), q[:, live] - q[:, live].mean(0)
                low = min(low, float(((p * q).sum(0) / np.sqrt((p**2).sum(0) * (q**2).sum(0))).min()))
    print(f"SAME lowest correlation of a live unit {low:.6f}", flush=True)
    raise SystemExit(0 if low >= 0.999 else 1)


# --- one run's code predicts the others -----------------------------------------------------------------------------


def components(code, n_train):
    """(2, people, TOP): each scan type's components, fitted on the training people (S.reduce)."""
    return S.reduce(code, np.arange(n_train), min(TOP, code.shape[2], n_train))


def groups_for(k):
    return {g: (a, b) for g, (a, b) in GROUPS.items() if b <= k} if k > 16 else SYNTHETIC_GROUPS[k]


SYNTHETIC_GROUPS = {10: {"1-3": (0, 3), "4-6": (3, 6), "7-10": (6, 10)}, 16: {"1-3": (0, 3), "4-6": (3, 6), "7-10": (6, 10), "11-16": (10, 16)}}


def pooled(y, p):
    """Stage 184's P: the share predicted of the summed variance of the scaled units."""
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def two_sets(x, targets, n_train):
    """Readouts fitted on four fifths of the training people. Returns, per target, (y, {readout: p}) for the training people (each from the readout that did not see
    them) and, per fold, the same for the new people."""
    n, edges = len(x), np.cumsum([0] + [t.shape[1] for t in targets])
    y_tr, p_tr, new = np.zeros((n_train, edges[-1])), {r: np.zeros((n_train, edges[-1])) for r in READOUTS}, []
    fresh = np.arange(n_train, n)
    for held in S.fold_list(n_train):
        fit, rest = np.setdiff1d(np.arange(n_train), held), np.concatenate([held, fresh])
        y_fit, y_rest = zip(*(S.standardize(t[fit], t[rest]) for t in targets))
        y_rest, p = np.hstack(y_rest), S.predict(x[fit], x[rest], np.hstack(y_fit))
        y_tr[held] = y_rest[: len(held)]
        for r in READOUTS:
            p_tr[r][held] = p[r][: len(held)]
        new.append((y_rest[len(held) :], {r: p[r][len(held) :] for r in READOUTS}))
    cut = lambda y, p: [(y[:, a:b], {r: p[r][:, a:b] for r in READOUTS}) for a, b in zip(edges, edges[1:])]
    return cut(y_tr, p_tr), list(zip(*(cut(y, p) for y, p in new)))


def cka(x, y, unbiased):
    """Linear CKA between two codes (units scaled by the caller). unbiased: Song et al.'s estimate of each HSIC, which reads 0 for unrelated codes."""
    k, m = (z @ z.T for z in (x - x.mean(0), y - y.mean(0)))
    n = len(x)

    def hsic(p, q):
        if not unbiased:
            return (p * q).sum()
        p, q = p - np.diag(np.diag(p)), q - np.diag(np.diag(q))
        return (p * q).sum() + p.sum() * q.sum() / ((n - 1) * (n - 2)) - 2 / (n - 2) * (p.sum(0) @ q.sum(0))

    return float(hsic(k, m) / np.sqrt(hsic(k, k) * hsic(m, m)))


def one_run(codes, i, n_train, shuffle=None):
    """Run i's code in each scan type predicts every other run's components in both scan types, and its own in the other scan type."""
    n, comps, wanted = codes[i].shape[1], {j: components(c, n_train) for j, c in codes.items()}, {j: c for j, c in codes.items()}
    if shuffle is not None:
        for j in codes:
            order = np.random.default_rng([shuffle, int(j)]).permutation(n)
            comps[j], wanted[j] = comps[j][:, order], wanted[j][:, order]
    k = comps[i].shape[2]
    groups, folds = groups_for(k), S.fold_list(n)
    counts, boot_tr, boot_new = S.counts_of(n), S.counts_of(n_train, seed=S.BOOT_SEED + 1), S.counts_of(n - n_train, seed=S.BOOT_SEED + 2)
    rng, m = np.random.default_rng(348), min(n - n_train, n_train)
    sets = [np.sort(rng.choice(n_train, m, replace=False)) for _ in range(DRAWS)]
    out, first = {}, next(iter(groups.values())) if MAIN not in groups else groups[MAIN]
    for v in (0, 1):
        where = [(j, w) for j in codes for w in (0, 1) if (j, w) != (i, v)]
        whole = [t for t, (j, w) in enumerate(where) if w == v]  # the same scan type, another run: also every unit, for the variance-weighted agreement
        targets = [comps[j][w] for j, w in where] + [wanted[where[t][0]][v] for t in whole]
        fitted, (train, new) = S.cross_fit(codes[i][v], targets, folds), two_sets(codes[i][v], targets, n_train)
        for t, (j, w) in enumerate(where):
            key, (y, p) = f"{v}|{j}|{w}|", fitted[t]
            out[key + "a"] = np.array([[S.scores(y[:, a:b], p[r][:, a:b])["a"] for a, b in groups.values()] for r in READOUTS])
            full = {r: S.scores(y, p[r]) for r in READOUTS}
            out[key + "spectrum"] = np.array([full[r]["spectrum"] for r in READOUTS])
            out[key + "each"] = np.array([1 - ((y - p[r]) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0) for r in READOUTS])
            yc, e = y - y.mean(0), y - p["kernel"]
            out[key + "cy"], out[key + "cr"] = yc.T @ yc / n, e.T @ e / n
            out[key + "boot"] = np.array([S.boot_a(y[:, a:b], p["kernel"][:, a:b], counts) for a, b in (groups.values() if w == v else [first])])
            (yt, pt), folds_new = train[t], new[t]
            out[key + "train"] = np.array([[np.mean([S.scores(yt[q][:, a:b], pt[r][q][:, a:b])["a"] for q in sets]) for a, b in groups.values()] for r in READOUTS])
            out[key + "train all"] = np.array([[S.scores(yt[:, a:b], pt[r][:, a:b])["a"] for a, b in groups.values()] for r in READOUTS])
            out[key + "new"] = np.array([[np.mean([S.scores(yn[:, a:b], pn[r][:, a:b])["a"] for yn, pn in folds_new]) for a, b in groups.values()] for r in READOUTS])
            a, b = first
            out[key + "boot train"] = S.boot_a(yt[:, a:b], pt["kernel"][:, a:b], boot_tr)
            out[key + "boot new"] = np.mean([S.boot_a(yn[:, a:b], pn["kernel"][:, a:b], boot_new) for yn, pn in folds_new], axis=0)
            if t in whole:
                q = len(where) + whole.index(t)
                (y, p), (yt, pt) = fitted[q], train[q]
                out[key + "P"] = np.array([[pooled(y, p[r]), np.mean([pooled(yt[s], pt[r][s]) for s in sets]), np.mean([pooled(yn, pn[r]) for yn, pn in new[q]])] for r in READOUTS])
                xs, ys = (S.standardize(c[:n_train], c)[1] for c in (codes[i][v], codes[j][v]))
                ys = ys if shuffle is None else ys[np.random.default_rng([shuffle, int(j)]).permutation(n)]
                out[key + "cka"] = np.array([cka(xs, ys, False), cka(xs[n_train:], ys[n_train:], True)])
        z = S.standardize(codes[i][v][:n_train], codes[i][v][:n_train])[0]
        lam = np.linalg.svd(z, compute_uv=False) ** 2
        out[f"{v}|share"], out[f"{v}|directions"] = np.array([lam[a:b].sum() / lam.sum() for a, b in groups.values()]), np.array(lam.sum() ** 2 / (lam**2).sum())
    return out, list(groups)


def agree_cmd(a):
    t0 = time.time()
    codes, n_train, _ = load(a.adni, a.kind)
    out, groups = one_run(codes, int(a.run), n_train, 348 if a.kind in SHUFFLED else None)
    np.savez(a.out, groups=groups, runs=list(codes), people=[n_train, codes[int(a.run)].shape[1] - n_train], **out)
    print(f"PART agree {a.kind} run {a.run}: {n_train} + {codes[int(a.run)].shape[1] - n_train} people, {time.time() - t0:.0f} s", flush=True)


# --- do the brain measures and the graphs repeat? --------------------------------------------------------------------


def read_cmd(a):
    """Stage 344's 84 measures and stage 331's graph test, read from each run; only how alike the runs are is kept."""
    import bias304 as F
    import both304 as B
    import code_to_code as T
    import core281 as C
    import graph331 as G

    P, t0 = G.P, time.time()
    codes, n_train, ids = load(a.adni, a.kind)
    names, rows, y, _, _ = B.table("whole", ids, a)
    held = rows >= n_train
    want = F.measures_of(a.measures)
    both = want + [x for x in G.NODES.values() if x not in want]
    m = y[:, [names.index(x) for x in both]]
    m = (m - m.mean(0)) / m.std(0)
    x = {s: (np.hstack(c) if a.how == "side" else c[VIEWS.index(a.how)])[rows] for s, c in codes.items()}
    p = np.array([C.cross_predict(c, m, T.fold_list(len(m)), F.reader)[1]["kernel"][held] for c in x.values()])  # (runs, new people, measures)
    truth, q = m[held], len(want)
    r2 = np.array([1 - ((truth - z) ** 2).sum(0) / ((truth - truth.mean(0)) ** 2).sum(0) for z in p])
    pairs = list(itertools.combinations(range(len(p)), 2))
    counts = S.counts_of(int(held.sum()), seed=S.BOOT_SEED + 3)

    def alike(u, v, w):
        """Correlation of two runs' predictions, for each row of weights w and each measure."""
        size = w.sum(1)[:, None]
        mu, mv = w @ u / size, w @ v / size
        return (w @ (u * v) / size - mu * mv) / np.sqrt((w @ u**2 / size - mu**2) * (w @ v**2 / size - mv**2))

    corr = np.array([alike(p[i][:, :q], p[j][:, :q], np.ones((1, int(held.sum()))))[0] for i, j in pairs])
    boot = np.array([alike(p[i][:, :q], p[j][:, :q], counts).mean(1) for i, j in pairs])
    apart = np.array([np.sqrt(((p[i][:, :q] - p[j][:, :q]) ** 2).mean(0)) for i, j in pairs])
    at = [both.index(z) for z in G.NODES.values()]
    z, true = P.draw(m[:, at], held, range(G.STUDIES))
    links = np.array([P.links_of(np.ones((1, int(held.sum()))), u[:, at], z)[0] for u in p])
    f1 = np.array([P.f1(k[None], true)["brain-table"][0][0] for k in links])
    edge = links[:, :, : P.SEVEN, P.SEVEN :].reshape(len(p), G.STUDIES, -1)
    real = (true | true.swapaxes(1, 2))[:, : P.SEVEN, P.SEVEN :].reshape(G.STUDIES, -1)
    other = np.random.default_rng(348).permutation(G.STUDIES)
    other = np.where(other == np.arange(G.STUDIES), (other + 1) % G.STUDIES, other)
    share = lambda u, v: float((u & v).sum() / max((u | v).sum(), 1))
    np.savez(a.out, names=want, runs=list(codes), people=[len(rows), int(held.sum())], r2=r2[:, :q], corr=corr, boot=boot, apart=apart, f1=f1.mean(1), nodes=list(G.NODES), node_r2=r2[:, at],
             links=edge.sum((1, 2)) / G.STUDIES, overlap=[share(edge[i], edge[j]) for i, j in pairs], chance=[(share(edge[i], edge[j][other]) + share(edge[i][other], edge[j])) / 2 for i, j in pairs],
             right=[share(edge[i] & real, edge[j] & real) for i, j in pairs], wrong=[share(edge[i] & ~real, edge[j] & ~real) for i, j in pairs])
    print(f"PART read {a.kind} {a.how}: {q} measures, {len(p)} runs, {len(rows)} people, {int(held.sum())} new, {time.time() - t0:.0f} s", flush=True)


# --- the join --------------------------------------------------------------------------------------------------------


def spread(v):
    v = np.asarray(v, dtype=np.float64)
    return [float(np.median(v)), float(v.min()), float(v.max())]


def ends(point, samples):
    return [float(point), *(float(x) for x in np.percentile(samples, [2.5, 97.5]))]


def kind_of(got, runs, groups):
    """One kind of code from its parts {run: arrays}: every statistic for every pair of runs (the two scan types averaged)."""
    pairs, same, cross = [(i, j) for i in runs for j in runs if i != j], lambda _: [(0, 0), (1, 1)], lambda _: [(0, 1), (1, 0)]
    mean = lambda i, j, what, views: np.mean([got[i][f"{v}|{j}|{w}|{what}"] for v, w in views], axis=0)
    out, boots = {"pairs": [f"{i} -> {j}" for i, j in pairs], "runs": list(runs)}, {}
    stat = {what: np.array([mean(i, j, what, same(0)) for i, j in pairs]) for what in ("a", "train", "train all", "new", "P", "cka", "spectrum", "each")}
    r, K = READOUTS.index("kernel"), {"linear": 0, "kernel": 1}
    for g, name in enumerate(groups):
        out[name] = {**{ro: spread(stat["a"][:, K[ro], g]) for ro in READOUTS}, "values": stat["a"][:, r, g].tolist(), "share": spread([np.mean([got[i][f"{v}|share"][g] for v in (0, 1)]) for i in runs]),
                     "train": spread(stat["train"][:, r, g]), "train, all": spread(stat["train all"][:, r, g]), "new": spread(stat["new"][:, r, g]), "drop": spread(stat["train"][:, r, g] - stat["new"][:, r, g]),
                     "train ridge": spread(stat["train"][:, 0, g]), "new ridge": spread(stat["new"][:, 0, g])}
        boots[name] = np.median([mean(i, j, "boot", same(0))[g] for i, j in pairs], axis=0)
        out[name]["interval"] = ends(out[name]["kernel"][0], boots[name])
    main = MAIN if MAIN in groups else groups[0]
    tr, nw = (np.array([mean(i, j, f"boot {x}", same(0)) for i, j in pairs]) for x in ("train", "new"))
    boots["new"], boots["drop"] = np.median(nw, axis=0), np.median(tr - nw, axis=0)
    out["weighted"] = {**{ro: spread(stat["P"][:, K[ro], 0]) for ro in READOUTS}, "train": spread(stat["P"][:, r, 1]), "new": spread(stat["P"][:, r, 2]), "values": stat["P"][:, r, 0].tolist()}
    out["cka"] = {"all people": spread(stat["cka"][:, 0]), "new people, unbiased": spread(stat["cka"][:, 1])}
    out["shared"] = {str(c): {ro: spread((stat["spectrum"][:, K[ro]] >= c).sum(1)) for ro in READOUTS} for c in (0.5, 0.9)}
    out["shared components"] = {str(c): spread((stat["each"][:, r] >= c).sum(1)) for c in (0.5, 0.9)}
    out["curve"] = np.median(stat["each"][:, r], axis=0).round(4).tolist()  # each component's agreement, the median over pairs
    out["effective directions"] = spread([np.mean([got[i][f"{v}|directions"] for v in (0, 1)]) for i in runs])
    # the other scan type
    g, rows = groups.index(main), {}
    for name, who, views in (("same scan, another run", pairs, same(0)), ("other scan, another run", pairs, cross(0)), ("other scan, same run", [(i, i) for i in runs], cross(0)),
                             ("T1 to FLAIR, another run", pairs, [(0, 1)]), ("FLAIR to T1, another run", pairs, [(1, 0)]), ("T1 to T1, another run", pairs, [(0, 0)]), ("FLAIR to FLAIR, another run", pairs, [(1, 1)])):
        rows[name] = {**{b: spread([mean(i, j, "a", views)[r, h] for i, j in who]) for h, b in enumerate(groups)}, "new": spread([mean(i, j, "new", views)[r, g] for i, j in who]), "train": spread([mean(i, j, "train", views)[r, g] for i, j in who])}
    out["scans"] = rows
    boots["other scan"] = np.median([np.mean([got[i][f"{v}|{j}|{w}|boot"][0] for v, w in cross(0)], axis=0) for i, j in pairs], axis=0)
    out["scans"]["other scan, another run"]["interval"] = ends(rows["other scan, another run"][main][0], boots["other scan"])
    return out, boots


def compare(c, a, bc, ba, name):
    """Contrastive minus autoencoder for one band: the gap, its interval, and whether the two models' ranges over pairs overlap."""
    x, y = c[name]["kernel"], a[name]["kernel"]
    return {"gap": ends(x[0] - y[0], bc[name] - ba[name]), "apart": bool(x[1] > y[2] or y[1] > x[2]), "contrastive": x, "autoencoder": y}


def word(d):
    gap, lo, hi = d["gap"]
    if abs(gap) >= MARGIN and (lo > 0 or hi < 0) and d["apart"]:
        return "CLEAR DIFFERENCE, " + ("contrastive" if gap > 0 else "autoencoder") + " runs agree more"
    return "NO DIFFERENCE THAT COUNTS" if abs(gap) < MARGIN and -MARGIN < lo and hi < MARGIN else "CANNOT TELL"


def saved_bias(folder, kind, order, gentle="a tenth"):
    """{how: (runs, measures)} bias with the gentler adjustment, and the unread share, from stages 328 and 344; "one" averages the two scan types within a run."""
    bias, unread = {}, {}
    for how in HOWS:
        rows, runs = {}, None
        for f in sorted(Path(folder).glob(f"bias_{kind}_{how}_*of6.npz")):
            with np.load(f) as d:
                j = d["ways"].astype(str).tolist().index(gentle)
                runs = [str(x).rsplit("_s", 1)[1] for x in d["labels"]]
                rows |= {str(x): (d["bias"][:, j, 0, i], d["unread"][:, 0, i]) for i, x in enumerate(d["names"])}
        assert set(rows) == set(order) and runs == [str(s) for s in OLD], (kind, how, runs, len(rows))
        bias[how], unread[how] = (np.array([rows[x][e] for x in order]).T for e in (0, 1))
    return {**bias, "one": (bias["T1"] + bias["FLAIR"]) / 2}, unread


def outputs(folder, adni, kind, order):
    """Measure 4 for one kind of code, and how far its reads and graph scores are from the saved ones."""
    got, far = {}, {}
    for h in HOWS:
        with np.load(Path(folder) / f"read_{kind}_{h}.npz") as d:
            got[h] = {k: d[k] for k in d.files}
        assert got[h]["names"].astype(str).tolist() == order
    if kind in SAVED:
        bias, unread = saved_bias(Path(adni) / SAVED[kind][0], kind, order)
        for h in HOWS:
            with np.load(Path(adni) / SAVED[kind][1] / f"graph_{kind}_{'both' if h == 'side' else h}_0of1.npz") as d:
                far[h] = [float(np.abs(1 - got[h]["r2"] - unread[h]).max()), float(np.abs(d["score"][:, 0] - got[h]["f1"]).max())]
    one = lambda k: (got["T1"][k] + got["FLAIR"][k]) / 2
    out, boots = {}, {}
    for scans, h in (("one scan", "one"), ("both scans", "side")):
        g = {k: one(k) if h == "one" else got[h][k] for k in ("r2", "corr", "boot", "apart", "f1", "overlap", "chance", "right", "wrong", "links")}
        sd, per = g["r2"].std(0, ddof=1), g["corr"].mean(0)
        worst = np.argsort(per)[:8]
        boots[scans] = np.median(g["boot"], axis=0)
        out[scans] = {"alike": {**{"pairs": spread(g["corr"].mean(1))}, "interval": ends(np.median(g["corr"].mean(1)), boots[scans]), "measures": spread(per)}, "apart": spread(g["apart"].mean(1)),
                      "R2": g["r2"].mean(1).tolist(), "SD of mean R2": float(g["r2"].mean(1).std(ddof=1)), "SD of R2, middle measure": float(np.median(sd)), "SD of R2, largest": [order[int(sd.argmax())], float(sd.max())],
                      "worst": [[order[i], float(per[i]), float(g["r2"][:, i].mean()), float(sd[i])] for i in worst], "each": per.round(4).tolist(), "each SD": sd.round(5).tolist(), "each R2": g["r2"].mean(0).round(4).tolist(),
                      "graph": {"F1": g["f1"].tolist(), "SD of F1": float(g["f1"].std(ddof=1)), "links a study": g["links"].tolist(), **{k: spread(g[k]) for k in ("overlap", "chance", "right", "wrong")}}}
        if kind in SAVED:
            b = bias[h]
            out[scans]["bias"] = {"runs": b.mean(1).tolist(), "SD of the mean": float(b.mean(1).std(ddof=1)), "SD, middle measure": float(np.median(b.std(0, ddof=1))), "SD, largest": [order[int(b.std(0, ddof=1).argmax())], float(b.std(0, ddof=1).max())]}
    return out, boots, far


def join(a):
    import bias304 as F

    folder, order = Path(a.parts), F.measures_of(a.measures)
    out, boots, reads, read_boots, far, missing = {"codes": {}, "order": order}, {}, {}, {}, {}, []
    late = Path(a.adni) / "stage348/late_ok"
    for kind, runs in RUNS.items():
        if kind in LATE and not late.exists():
            missing.append(kind)
            continue
        got = {}
        for s in runs:
            with np.load(folder / f"agree_{kind}_{s}.npz") as d:
                assert [int(x) for x in d["runs"]] == list(runs)
                got[s], groups, out["people"] = {k: d[k] for k in d.files}, d["groups"].astype(str).tolist(), d["people"].tolist()
        out["codes"][kind], boots[kind] = kind_of(got, runs, groups)
        if kind in READ + LATE:
            reads[kind], read_boots[kind], far[kind] = outputs(folder, a.adni, kind, order)
    out |= {"missing": missing, "outputs": reads, "reads repeat": far, "gaps": {}, "output gaps": {}}
    for where, (c, x) in PAIRED.items():
        if c in missing:
            continue
        p, q = out["codes"][c], out["codes"][x]
        out["gaps"][where] = {b: compare(p, q, boots[c], boots[x], b) for b in GROUPS}
        for what, u, v in (("new people", p[MAIN]["new"], q[MAIN]["new"]), ("drop from training to new people", p[MAIN]["drop"], q[MAIN]["drop"]), ("other scan", p["scans"]["other scan, another run"][MAIN], q["scans"]["other scan, another run"][MAIN])):
            b = {"new people": "new", "drop from training to new people": "drop"}.get(what, what)
            out["gaps"][where][what] = {"gap": ends(u[0] - v[0], boots[c][b] - boots[x][b]), "apart": bool(u[1] > v[2] or v[1] > u[2]), "contrastive": u, "autoencoder": v}
        out["output gaps"][where] = {s: ends(reads[c][s]["alike"]["interval"][0] - reads[x][s]["alike"]["interval"][0], read_boots[c][s] - read_boots[x][s]) for s in ("one scan", "both scans")}
    Path(a.out).write_text(json.dumps(out))
    print("JOINED", list(out["codes"]), "missing", missing, flush=True)


# --- the rule --------------------------------------------------------------------------------------------------------


def gates(d):
    repeat = {k: abs(d["codes"][k][MAIN]["kernel"][0] - v) for k, v in REPEAT.items()}
    noise = [x for k in SHUFFLED for x in d["codes"][k][MAIN]["values"]]
    return {f"repeats earlier stages within {max(*repeat.values(), 1e-12):.1e}": max(repeat.values()) <= TOL, f"people shuffled: agreement {min(noise):+.3f} to {max(noise):+.3f}": NOISE[0] <= min(noise) and max(noise) <= NOISE[1]}


def rule(path_, out=None):
    d = json.loads(Path(path_).read_text())
    ok, far = gates(d), max(max(v) for x in d["reads repeat"].values() for v in x.values())
    t = lambda v, n=3: f"{v[0]:.{n}f} ({v[1]:.{n}f} to {v[2]:.{n}f})"
    g3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [f"People: {d['people'][0]} trained on, {d['people'][1]} new. Not made: {', '.join(d['missing']) or 'nothing'}", "CHECKS"] + [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()]
    lines.append(f"  reads and graph scores repeat the saved ones within {max(far, 1e-12):.1e}: {'passes' if far <= SAME else 'FAILS: measure 4 is not shown'}")
    if not all(ok.values()):
        lines.append("A CHECK FAILS: NOTHING IS RULED")
    else:
        lines.append("\nTHE RULE: agreement over components 1-20, contrastive minus autoencoder")
        for where in RULED:
            v = d["gaps"][where][MAIN]
            lines.append(f"  {where}: {t(v['contrastive'])} against {t(v['autoencoder'])}; gap {g3(v['gap'])}; ranges {'apart' if v['apart'] else 'overlap'}: {word(v)}")
        lines.append("\nDESCRIBED FROM HERE ON. Median over pairs of runs (lowest to highest)")
        lines.append("\n1. Agreement by band, kernel | ridge | share of the code's variance")
        for k, c in d["codes"].items():
            lines.append(f"  {k} {NAMES[k]}")
            lines += [f"    {b:7s} {t(c[b]['kernel'])} | {c[b]['linear'][0]:.3f} | {c[b]['share'][0]:.3f}" for b in GROUPS]
            s = c["shared"]
            lines.append(f"    whole code, by variance {t(c['weighted']['kernel'])} | {c['weighted']['linear'][0]:.3f}; linear CKA {t(c['cka']['all people'])}, new people {t(c['cka']['new people, unbiased'])}; effective directions {c['effective directions'][0]:.0f}")
            lines.append(f"    of the first 100 directions, shared at .5: {t(s['0.5']['kernel'], 0)}, at .9: {t(s['0.9']['kernel'], 0)}; components one by one: {t(c['shared components']['0.5'], 0)}, {t(c['shared components']['0.9'], 0)}")
        lines.append("\n   Gaps, contrastive minus autoencoder")
        for where, bands in d["gaps"].items():
            lines.append(f"  {where}")
            lines += [f"    {b:33s} {g3(v['gap'])}, ranges {'apart' if v['apart'] else 'overlap'}" for b, v in bands.items()]
        lines.append("\n2. The same readout on training people it did not see and on new people")
        for k, c in d["codes"].items():
            lines.append(f"  {k:5s} " + "; ".join(f"{b}: {c[b]['train'][0]:.3f} -> {c[b]['new'][0]:.3f}" for b in GROUPS) + f"; whole code {c['weighted']['train'][0]:.3f} -> {c['weighted']['new'][0]:.3f}; drop 1-20 {t(c[MAIN]['drop'])}")
        lines.append("\n3. The other scan type, components 1-20 (all people | training | new)")
        for k, c in d["codes"].items():
            lines.append(f"  {k}")
            lines += [f"    {n:28s} {t(v[MAIN])} | {v['train'][0]:.3f} | {v['new'][0]:.3f}; 21-50 {v['21-50'][0]:.3f}, 51-100 {v['51-100'][0]:.3f}" for n, v in c["scans"].items()]
        if far <= SAME:
            lines.append("\n4. The outputs, from run to run")
            for k, o in d["outputs"].items():
                for scans, v in o.items():
                    lines.append(f"  {k} {scans}: two runs' predicted measures correlate {t(v['alike']['pairs'])} (over measures {t(v['alike']['measures'])}), differ by {t(v['apart'])} SD")
                    lines.append(f"      R2 of the runs {', '.join(f'{x:.3f}' for x in v['R2'])}, SD {v['SD of mean R2']:.4f}; one measure: SD {v['SD of R2, middle measure']:.4f}, largest {v['SD of R2, largest'][1]:.3f} ({v['SD of R2, largest'][0]})")
                    if "bias" in v:
                        b = v["bias"]
                        lines.append(f"      bias of the runs {', '.join(f'{x:.3f}' for x in b['runs'])}, SD {b['SD of the mean']:.4f}; one measure: SD {b['SD, middle measure']:.4f}, largest {b['SD, largest'][1]:.3f} ({b['SD, largest'][0]})")
                    g = v["graph"]
                    lines.append(f"      graph F1 {', '.join(f'{x:.3f}' for x in g['F1'])}, SD {g['SD of F1']:.4f}; links both runs find {t(g['overlap'])}, by chance {g['chance'][0]:.3f}; right links {g['right'][0]:.3f}, wrong links {g['wrong'][0]:.3f}")
                    lines.append("      repeat worst (correlation, R2): " + ", ".join(f"{n} {x:.2f}, {y:.2f}" for n, x, y, _ in v["worst"][:5]))
            lines.append("  Contrastive minus autoencoder, correlation of two runs' predicted measures")
            lines += [f"    {w}, {s}: {g3(v)}" for w, x in d["output gaps"].items() for s, v in x.items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="", flush=True)


# --- the synthetic reference (this PC) ------------------------------------------------------------------------------


def synthetic_cmd(a):
    """Stage 184's codes and folds, in bands, and each true factor's own part over the runs."""
    out, saved = {}, json.loads((Path(a.root) / "stage184/synthetic.json").read_text())["widths"]
    for width in ("10", "16"):
        codes, _, own, names = S.load_synthetic(width, a.root)
        k, n = int(width), len(own)
        groups, folds, counts = {"all": (0, k), **SYNTHETIC_GROUPS[k]}, S.fold_list(n), S.counts_of(n)
        comps = {j: S.reduce(c, np.arange(n), k) for j, c in codes.items()}
        rows, parts_ = {side: {g: {} for g in groups} for side in "CA"}, {side: {} for side in "CA"}
        for i in codes:
            mates = [j for j in codes if j != i and S.side_of(j) == S.side_of(i)]
            for v in (0, 1):
                fitted = S.cross_fit(codes[i][v], [comps[j][v] for j in mates] + [codes[j][v] for j in mates] + [own], folds)
                for t, j in enumerate(mates):
                    y, p = fitted[t]
                    for g, (lo, hi) in groups.items():
                        q = (y, p) if g != "all" else fitted[len(mates) + t]  # "all": the units themselves, as stage 184 scored them
                        rows[S.side_of(i)][g].setdefault((i, j), []).append((S.scores(q[0][:, lo:hi], q[1]["kernel"][:, lo:hi])["a"], S.scores(q[0][:, lo:hi], q[1]["linear"][:, lo:hi])["a"], S.boot_a(q[0][:, lo:hi], q[1]["kernel"][:, lo:hi], counts)))
                y, p = fitted[-1]
                parts_[S.side_of(i)].setdefault(i, []).append(1 - ((y - p["kernel"]) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0))
            print(f"width {width}: {i}", flush=True)
        o = out[width] = {"factors": names, "bands": {}, "own": {}, "runs": {side: sum(S.side_of(j) == side for j in codes) for side in "CA"}}
        boots = {}
        for side in "CA":
            share = {g: [np.mean([(lambda lam: lam[lo:hi].sum() / lam.sum())(np.linalg.svd(S.standardize(codes[j][v], codes[j][v])[0], compute_uv=False) ** 2) for v in (0, 1)]) for j in codes if S.side_of(j) == side] for g, (lo, hi) in groups.items()}
            for g in groups:
                r = rows[side][g].values()
                boots[side, g] = np.median([np.mean([x[2] for x in z], axis=0) for z in r], axis=0)
                o["bands"].setdefault(g, {})[side] = {"kernel": spread([np.mean([x[0] for x in z]) for z in r]), "linear": spread([np.mean([x[1] for x in z]) for z in r]), "share": spread(share[g])}
            per = np.array(list(parts_[side].values()))  # (runs, scan types, factors)
            o["own"][side] = {f: {"median": float(np.median(per.mean(1)[:, q])), "SD": float(per.mean(1)[:, q].std(ddof=1)), "lowest": float(per.mean(1)[:, q].min()), "highest": float(per.mean(1)[:, q].max()), "lost in": int((per[:, :, q].min(1) < S.OWN_FLOOR).sum())} for q, f in enumerate(names)}
        for g in groups:
            c, x = (o["bands"][g][side]["kernel"] for side in "CA")
            o["bands"][g]["gap"] = ends(c[0] - x[0], boots["C", g] - boots["A", g])
        old = saved[width]["cell"]
        o["distance to stage 184"] = max(abs(o["bands"]["all"][side]["kernel"][0] - old[side]["kernel"]["a"]["median"]) for side in "CA")
        assert o["distance to stage 184"] < 1e-6, o["distance to stage 184"]
    Path(a.out).write_text(json.dumps(out, indent=1))
    t = lambda v: f"{v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})"
    for width, o in out.items():
        print(f"\nSYNTHETIC, {width} units, {o['runs']['C']} runs a model; repeats stage 184 within {max(o['distance to stage 184'], 1e-12):.0e}")
        for g, v in o["bands"].items():
            print(f"  {g:6s} contrastive {t(v['C']['kernel'])}, share {v['C']['share'][0]:.3f}; autoencoder {t(v['A']['kernel'])}, share {v['A']['share'][0]:.3f}; gap {v['gap'][0]:+.3f} [{v['gap'][1]:+.3f}, {v['gap'][2]:+.3f}]")
        for f in o["factors"]:
            print(f"  own part of {f:10s} " + "; ".join(f"{n} {v['median']:.3f}, SD {v['SD']:.3f}, {v['lowest']:.2f} to {v['highest']:.2f}, lost in {v['lost in']}" for n, v in (("contrastive", o["own"]["C"][f]), ("autoencoder", o["own"]["A"][f]))))
    print("SYNTHETIC DONE", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("list", "files"):
        q = sub.add_parser(cmd)
        q.add_argument("which", choices=("main", "late"))
        q.add_argument("--adni")
    q = sub.add_parser("same")
    q.add_argument("new"), q.add_argument("saved")
    q = sub.add_parser("agree")
    q.add_argument("out")
    for flag in ("--kind", "--run", "--adni"):
        q.add_argument(flag, required=True)
    q = sub.add_parser("read")
    q.add_argument("out")
    for flag in ("--kind", "--how", "--measures", "--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs"):
        q.add_argument(flag, required=True)
    q = sub.add_parser("join")
    q.add_argument("out")
    for flag in ("--parts", "--adni", "--measures"):
        q.add_argument(flag, required=True)
    q = sub.add_parser("rule")
    q.add_argument("result"), q.add_argument("--out")
    q = sub.add_parser("synthetic")
    q.add_argument("out"), q.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    a = p.parse_args()
    {"list": lambda a: print("\n".join(" ".join(x) for x in parts(a.which))), "files": files_cmd, "same": same_cmd, "agree": agree_cmd, "read": read_cmd, "join": join, "rule": lambda a: rule(a.result, a.out),
     "synthetic": synthetic_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
