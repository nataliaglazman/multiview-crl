"""Stage 182 (rules in causal/stage182/NOTES.md, written before any ADNI result): does FastICA split ADNI's 2 mm
contrastive codes into components that reproduce across training seeds?

    python ica_stability.py simulate OUT.json [--reps N] [--seed S]                      # PC, synthetic data only
    python ica_stability.py score OUT.json --exports20 DIR --ae20 DIR [--exports1 DIR]   # cluster, CPU
    python ica_stability.py rules SCORE.json --sim SIM.json [--summary TXT]              # PC

Two views identify the shared content only as a block: any invertible remix of a code holds it as well, and two
training seeds are two remixes. ICA picks one remix, by non-Gaussianity. If the content has independent non-Gaussian
parts, each seed's ICA finds them and the two seeds' components agree one to one. If not, ICA's pick is arbitrary, and
the seeds' components agree no better than random rotations of the same two codes do.

Per view and pair of seeds, each code's FastICA (as many components as the code has units) is fitted on one set of
subjects and read on the held-out subjects, and the two codes' components are matched one to one (Hungarian) on
|Spearman correlation|. The same is done for PCA and for random rotations of each code's whitened units. A component
reproduces when its matched |rho| exceeds the 95th percentile of the largest matched |rho| over the rotations.

Design "halves" (the rule's): the two codes' ICAs are fitted on disjoint halves of all subjects, in both assignments,
and compared on all subjects, so a direction both pick cannot come from the same subjects' quirks. Design "same"
(described): both fitted on the training subjects and compared on the held-out ones; in simulation its null is
inflated, because two fits on the same subjects pick the same sample quirks. Everything written is an aggregate over
subjects.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

N_TRAIN, N_VAL, N_TEST = 1121, 275, 156  # the ADNI bank's split (HANDOFF section 3)
UNITS = 20
ROTATIONS = 200
QUANTILE = 95
MAX_ITER, TOL = 500, 1e-5  # factoriser.py's tolerance. A code's Gaussian part never converges, so more iterations only
# rotate it: on a simulated pair (design "halves"), 2,000 iterations gave the same count and components as 500
SPLIT_SEED = 182
RANK_TOL = 1e-6

LATENT = 17  # about the label-free width ADNI's codes level off at (stage 127)
KINDS = ("null", "weak", "strong")
NOISES = (0.3, 0.6)
HARMONICS = (0.0, 0.3)
DESIGNS = ("halves", "same")
PLANTED_MATCH = 0.5  # a reproduced pair recovers a planted source when both its components correlate this well


# --- the statistic -------------------------------------------------------------------------------------------------


def effective_rank(x):
    """How many directions of x's standardized covariance carry more than RANK_TOL of the largest eigenvalue."""
    z = (x - x.mean(0)) / np.where(x.std(0) < 1e-12, 1.0, x.std(0))
    values = np.linalg.eigvalsh(np.cov(z, rowvar=False))
    return int((values > values.max() * RANK_TOL).sum())


class Whitener:
    """Centre and whiten with the fit rows' covariance, keeping k directions (largest first)."""

    def __init__(self, x, k):
        self.mean = x.mean(0)
        xc = x - self.mean
        values, vectors = np.linalg.eigh(xc.T @ xc / (len(x) - 1))
        order = np.argsort(values)[::-1][:k]
        self.w = vectors[:, order] / np.sqrt(values[order])

    def __call__(self, x):
        return (x - self.mean) @ self.w


def ica_scores(x_fit, x_read, k, seed):
    """FastICA with k components fitted on x_fit; the components' scores on x_read and whether it converged."""
    from sklearn.decomposition import FastICA

    model = FastICA(n_components=k, whiten="unit-variance", fun="logcosh", max_iter=MAX_ITER, tol=TOL,
                    random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x_fit)
    return model.transform(x_read), bool(model.n_iter_ < MAX_ITER)


def pca_scores(x_fit, x_read, k):
    """The k leading principal components of x_fit's standardized units, scored on x_read."""
    mean, sd = x_fit.mean(0), x_fit.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    values, vectors = np.linalg.eigh(np.cov((x_fit - mean) / sd, rowvar=False))
    order = np.argsort(values)[::-1][:k]
    return ((x_read - mean) / sd) @ vectors[:, order]


def orthogonal(k, rng):
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    return q * np.sign(np.diag(r))


def rank_unit(x):
    """Columns replaced by their centred ranks, scaled to unit norm: inner products are Spearman correlations."""
    from scipy.stats import rankdata

    r = rankdata(x, axis=0).astype(np.float64)
    r -= r.mean(0)
    norm = np.linalg.norm(r, axis=0)
    return r / np.where(norm == 0, 1.0, norm)


def match(a, b):
    """One-to-one match of a's and b's columns (rank-unit) on |Spearman|: matched values, largest first, and indices."""
    from scipy.optimize import linear_sum_assignment

    c = np.abs(a.T @ b)
    i, j = linear_sum_assignment(-c)
    order = np.argsort(-c[i, j])
    return c[i, j][order], i[order], j[order]


def rotation_null(read_a, read_b, rng, rotations=ROTATIONS):
    """Matched |rho| of random rotations of two whitened codes: per draw, the mean and the largest."""
    means, tops = [], []
    k = min(read_a.shape[1], read_b.shape[1])
    for _ in range(rotations):
        m = match(rank_unit(read_a[:, :k] @ orthogonal(k, rng)), rank_unit(read_b[:, :k] @ orthogonal(k, rng)))[0]
        means.append(m.mean())
        tops.append(m.max())
    return np.array(means), np.array(tops)


def compare(fit_a, read_a, fit_b, read_b, rng, seeds=(1, 2), rotations=ROTATIONS):
    """One pair of codes, each fitted on its own fit rows and read on the shared read rows."""
    k = min(effective_rank(fit_a), effective_rank(fit_b))
    sa, ca = ica_scores(fit_a, read_a, k, seeds[0])
    sb, cb = ica_scores(fit_b, read_b, k, seeds[1])
    ua, ub = rank_unit(sa), rank_unit(sb)
    ica, ia, ib = match(ua, ub)
    pca = match(rank_unit(pca_scores(fit_a, read_a, k)), rank_unit(pca_scores(fit_b, read_b, k)))[0]
    means, tops = rotation_null(Whitener(fit_a, k)(read_a), Whitener(fit_b, k)(read_b), rng, rotations)
    threshold = float(np.percentile(tops, QUANTILE))
    return {
        "k": k,
        "converged": [ca, cb],
        "ica": ica.tolist(),
        "pca": pca.tolist(),
        "rotation_mean": float(means.mean()),
        "rotation_mean_p95": float(np.percentile(means, QUANTILE)),
        "threshold": threshold,
        "ica_count": int((ica > threshold).sum()),
        "pca_count": int((pca > threshold).sum()),
        "ica_mcc": float(ica.mean()),
        "pca_mcc": float(pca.mean()),
    }, (ua, ub, ia, ib)


def halves(n, seed=SPLIT_SEED):
    order = np.random.default_rng(seed).permutation(n)
    return np.sort(order[: n // 2]), np.sort(order[n // 2:])


def pair(train_a, held_a, train_b, held_b, design, rng, rotations=ROTATIONS):
    """The statistic for one pair of codes under one design. "halves" fits each code on its own half of all subjects,
    in both assignments, and reads both on all subjects; its count is the smaller of the two assignments', its other
    numbers their mean. "same" fits both on the training subjects and reads them on the held-out ones."""
    if design == "same":
        result, extra = compare(train_a, held_a, train_b, held_b, rng, rotations=rotations)
        return result, [extra]
    all_a, all_b = np.vstack([train_a, held_a]), np.vstack([train_b, held_b])
    h1, h2 = halves(len(all_a))
    one, e1 = compare(all_a[h1], all_a, all_b[h2], all_b, rng, rotations=rotations)
    two, e2 = compare(all_a[h2], all_a, all_b[h1], all_b, rng, seeds=(3, 4), rotations=rotations)
    merged = {
        "k": one["k"],
        "converged": one["converged"] + two["converged"],
        "assignments": [one, two],
        "ica_count": min(one["ica_count"], two["ica_count"]),
        "pca_count": min(one["pca_count"], two["pca_count"]),
    }
    for key in ("ica_mcc", "pca_mcc", "rotation_mean", "rotation_mean_p95", "threshold"):
        merged[key] = (one[key] + two[key]) / 2
    return merged, [e1, e2]


def cross_r2(train_a, held_a, train_b, held_b):
    """How well code a predicts code b linearly: least squares on training subjects, mean held-out R2 over b's units."""
    xa = np.hstack([train_a, np.ones((len(train_a), 1))])
    beta, *_ = np.linalg.lstsq(xa, train_b, rcond=None)
    pred = np.hstack([held_a, np.ones((len(held_a), 1))]) @ beta
    resid = ((held_b - pred) ** 2).sum(0)
    total = ((held_b - held_b.mean(0)) ** 2).sum(0)
    return float(np.mean(1 - resid / total))


def kurtosis_profile(scores):
    """Excess kurtosis and skewness of each component's scores (aggregates)."""
    from scipy.stats import kurtosis, skew

    return {"excess_kurtosis": kurtosis(scores, axis=0).tolist(), "skewness": skew(scores, axis=0).tolist()}


# --- the null and power simulation (PC, synthetic only) --------------------------------------------------------------


def standardize(x):
    return (x - x.mean(0)) / x.std(0)


def planted(kind, n, rng):
    """The planted non-Gaussian sources of one kind, standardized (columns)."""
    if kind == "null":
        return np.zeros((n, 0))
    if kind == "weak":  # three mildly skewed sources (skewness .71, excess kurtosis .75)
        return standardize(rng.gamma(8.0, size=(n, 3)))
    cols = [  # strong: skewed, heavy-tailed and bimodal sources
        rng.gamma(2.0, size=n),
        rng.gamma(2.0, size=n),
        rng.laplace(size=n),
        rng.choice([-1.0, 1.0], size=n) + 0.5 * rng.standard_normal(n),
        rng.gamma(8.0, size=n),
    ]
    return standardize(np.stack(cols, 1))


def mixing(rng, latent, units):
    """A well-conditioned random map, as a code trained for uniformity is: each latent onto its own orthonormal
    direction, scaled by a factor between 0.6 and 1.4 (so PCA has unequal variances to order)."""
    q, _ = np.linalg.qr(rng.standard_normal((units, latent)))
    return rng.uniform(0.6, 1.4, size=(latent, 1)) * q.T


def simulated_codes(rng, n, kind, noise, harmonic, latent=LATENT, units=UNITS, seeds=3):
    """Latent sources (planted first, the rest Gaussian) and `seeds` codes, each its own well-conditioned random map of
    them plus, at weight `harmonic`, six squares and products (item 33's harmonics), standardized, plus reading
    noise."""
    p = planted(kind, n, rng)
    z = np.hstack([p, rng.standard_normal((n, latent - p.shape[1]))])
    h = standardize(np.stack([z[:, 5] ** 2, z[:, 6] ** 2, z[:, 5] * z[:, 6], z[:, 6] * z[:, 7], z[:, 7] * z[:, 8],
                              z[:, 0] * z[:, 5]], 1))
    codes = []
    for _ in range(seeds):
        x = z @ mixing(rng, latent, units)
        if harmonic:
            hx = h @ rng.standard_normal((h.shape[1], units))
            x = x + harmonic * hx * (x.std(0) / hx.std(0))
        codes.append(standardize(x) + noise * rng.standard_normal((n, units)))
    return z, p.shape[1], codes, h


def recovered(extras, z_read, n_planted, h_read=None):
    """Per assignment: the planted sources that reproduced pairs recover, how many reproduced pairs are instead a
    harmonic (a curve: both components correlate PLANTED_MATCH with one square or product), and how many are neither."""
    out = []
    for (ua, ub, ia, ib), count in extras:
        zp = rank_unit(z_read[:, :n_planted]) if n_planted else np.zeros((len(z_read), 0))
        hp = rank_unit(h_read) if h_read is not None else np.zeros((len(z_read), 0))
        found, curves, false = set(), 0, 0
        for a, b in zip(ia[:count], ib[:count]):
            hits = [s for s in range(n_planted)
                    if abs(ua[:, a] @ zp[:, s]) >= PLANTED_MATCH and abs(ub[:, b] @ zp[:, s]) >= PLANTED_MATCH]
            bends = [t for t in range(hp.shape[1])
                     if abs(ua[:, a] @ hp[:, t]) >= PLANTED_MATCH and abs(ub[:, b] @ hp[:, t]) >= PLANTED_MATCH]
            if hits:
                found.update(hits)
            elif bends:
                curves += 1
            else:
                false += 1
        out.append((found, curves, false))
    return out


def simulate(out, reps, seed, rotations=ROTATIONS, kinds=KINDS):
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_VAL + N_TEST
    cells = []
    started = time.time()
    for kind in kinds:
        for noise in NOISES:
            for harmonic in HARMONICS:
                for design in DESIGNS:
                    if design == "same" and not (kind == "null" and noise == NOISES[0]):
                        continue  # the naive design is simulated only to show its inflated null
                    runs = []
                    for rep in range(reps):
                        z, n_planted, codes, h = simulated_codes(rng, n, kind, noise, harmonic)
                        tr, he = slice(0, N_TRAIN), slice(N_TRAIN, n)
                        read = he if design == "same" else slice(0, n)
                        pairs = []
                        for a, b in ((0, 1), (0, 2), (1, 2)):
                            result, extras = pair(codes[a][tr], codes[a][he], codes[b][tr], codes[b][he], design, rng,
                                                  rotations)
                            counts = ([result["ica_count"]] if design == "same"
                                      else [x["ica_count"] for x in result["assignments"]])
                            rec = recovered(list(zip(extras, counts)), z[read], n_planted,
                                            h[read] if harmonic else None)
                            found = set.intersection(*[r[0] for r in rec]) if rec else set()
                            pairs.append({
                                "ica_count": result["ica_count"],
                                "pca_count": result["pca_count"],
                                "ica_mcc": result["ica_mcc"],
                                "pca_mcc": result["pca_mcc"],
                                "rotation_mean": result["rotation_mean"],
                                "threshold": result["threshold"],
                                "recovered": len(found),
                                "curves": max(r[1] for r in rec),
                                "false": max(r[2] for r in rec),
                                "converged": float(np.mean(result["converged"])),
                                "cross_r2": cross_r2(codes[a][tr], codes[a][he], codes[b][tr], codes[b][he]),
                            })
                        runs.append({"pairs": pairs, "min_count": min(p["ica_count"] for p in pairs)})
                    cells.append({"kind": kind, "noise": noise, "harmonic": harmonic, "design": design,
                                  "planted": int({"null": 0, "weak": 3, "strong": 5}[kind]), "runs": runs})
                    c = cells[-1]
                    print(f"{kind:6s} noise {noise} harmonic {harmonic} {design:5s}: " + cell_line(c)
                          + f"  ({time.time() - started:.0f} s)", flush=True)
                    Path(out).write_text(json.dumps(settings(reps, seed, rotations) | {"cells": cells}, indent=1))
    print("SIMULATED", out, flush=True)


def settings(reps, seed, rotations):
    return {"settings": {"n_train": N_TRAIN, "n_heldout": N_VAL + N_TEST, "units": UNITS, "latent": LATENT,
                         "reps": reps, "seed": seed, "rotations": rotations, "quantile": QUANTILE,
                         "planted_match": PLANTED_MATCH, "split_seed": SPLIT_SEED}}


def interval(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def cell_line(cell):
    flat = [p for r in cell["runs"] for p in r["pairs"]]
    m = lambda key: interval([p[key] for p in flat])  # noqa: E731
    mins = [r["min_count"] for r in cell["runs"]]
    return (f"count {m('ica_count')[0]:.2f} [{m('ica_count')[1]:.0f}, {m('ica_count')[2]:.0f}], "
            f"min over pairs >=1 in {np.mean(np.array(mins) >= 1):.2f}, >=2 in {np.mean(np.array(mins) >= 2):.2f}; "
            f"recovered {m('recovered')[0]:.2f}, curves {m('curves')[0]:.2f}, false {m('false')[0]:.2f}; "
            f"ICA {m('ica_mcc')[0]:.3f}, PCA {m('pca_mcc')[0]:.3f} (count {m('pca_count')[0]:.2f}), "
            f"rotations {m('rotation_mean')[0]:.3f}, threshold {m('threshold')[0]:.3f}; "
            f"cross R2 {m('cross_r2')[0]:.2f}; converged {m('converged')[0]:.2f}")


# --- score (cluster, CPU) ----------------------------------------------------------------------------------------------

VIEWS = ("T1", "FLAIR")
SEEDS = (42, 1, 2)
SEEDS_1MM = (1, 2)  # seed 42's 1 mm contrastive export stays unread: stage 157's confirmation stays blind
RULE_DESIGN = "halves"
OTHER_DESIGN = "same"
NULL_SEED = 182


def code_paths(a):
    """group -> {seed: path}: the rule's two 2 mm groups, and the described 1 mm contrastive pair."""
    groups = {
        "contrastive_2mm": {s: f"{a.exports20}/adni_n4_96_codebatch_predict1_c20_20k_j3_s{s}.npz" for s in SEEDS},
        "autoencoder_2mm": {s: f"{a.ae20}/ae96_u20_s{s}/trained.npz" for s in SEEDS},
    }
    if a.exports1:
        groups["contrastive_1mm"] = {
            s: f"{a.exports1}/adni_n4_192_codebatch_predict1_c20_20k_j6_s{s}.npz" for s in SEEDS_1MM}
    return groups


def load_group(paths):
    """seed -> (train (2, n, d), held-out (2, m, d)), after checking every seed has the same subjects in one order."""
    out, ids = {}, None
    for seed, path in paths.items():
        d = np.load(path)
        these = (d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str))
        if ids is None:
            ids = these
        elif not (np.array_equal(ids[0], these[0]) and np.array_equal(ids[1], these[1])):
            raise SystemExit(f"{path}: its subjects differ from seed {next(iter(paths))}'s")
        held = np.concatenate([d["code_val"], d["code_test"]], axis=1)
        out[seed] = (np.asarray(d["code_train"], dtype=np.float64), np.asarray(held, dtype=np.float64))
    return out, (len(ids[0]), len(ids[1]))


def within(train, held, rng, rotations):
    """One code against itself: ICA fitted on the two halves of all subjects, compared on all subjects."""
    x = np.vstack([train, held])
    h1, h2 = halves(len(x))
    result, _ = compare(x[h1], x, x[h2], x, rng, rotations=rotations)
    return {k: result[k] for k in ("k", "ica_count", "pca_count", "ica_mcc", "pca_mcc", "rotation_mean",
                                   "threshold", "ica", "converged")}


def profile(train, held):
    """The shape of one code's ICA components (fitted on all training subjects, read on held-out ones)."""
    k = effective_rank(train)
    scores, converged = ica_scores(train, held, k, 0)
    p = kurtosis_profile(scores)
    order = np.argsort(-np.abs(p["excess_kurtosis"]))
    return {"k": k, "converged": converged, "excess_kurtosis": np.asarray(p["excess_kurtosis"])[order].tolist(),
            "skewness": np.asarray(p["skewness"])[order].tolist()}


def score(out, a, rotations=ROTATIONS):
    rng = np.random.default_rng(NULL_SEED)
    report = {"settings": settings(None, NULL_SEED, rotations)["settings"] | {"rule_design": RULE_DESIGN,
                                                                              "max_iter": MAX_ITER, "tol": TOL},
              "groups": {}}
    started = time.time()
    for group, paths in code_paths(a).items():
        codes, (n_train, n_held) = load_group(paths)
        g = {"seeds": list(paths), "subjects": {"train": n_train, "heldout": n_held}, "views": {}}
        for v, view in enumerate(VIEWS):
            pairs = {}
            seeds = list(paths)
            for i, sa in enumerate(seeds):
                for sb in seeds[i + 1:]:
                    (ta, ha), (tb, hb) = codes[sa], codes[sb]
                    entry = {"cross_r2": (cross_r2(ta[v], ha[v], tb[v], hb[v]) + cross_r2(tb[v], hb[v], ta[v], ha[v])) / 2}
                    for design in (RULE_DESIGN, OTHER_DESIGN):
                        result, _ = pair(ta[v], ha[v], tb[v], hb[v], design, rng, rotations)
                        entry[design] = result
                    pairs[f"{sa}-{sb}"] = entry
                    print(f"{group} {view} {sa}-{sb}: {RULE_DESIGN} count {entry[RULE_DESIGN]['ica_count']} "
                          f"(PCA {entry[RULE_DESIGN]['pca_count']}), {OTHER_DESIGN} count "
                          f"{entry[OTHER_DESIGN]['ica_count']}; ICA {entry[RULE_DESIGN]['ica_mcc']:.3f} against "
                          f"rotations {entry[RULE_DESIGN]['rotation_mean']:.3f} (threshold "
                          f"{entry[RULE_DESIGN]['threshold']:.3f}); cross R2 {entry['cross_r2']:.2f} "
                          f"({time.time() - started:.0f} s)", flush=True)
            g["views"][view] = {
                "pairs": pairs,
                "within": {str(s): within(codes[s][0][v], codes[s][1][v], rng, rotations) for s in seeds},
                "profile": {str(s): profile(codes[s][0][v], codes[s][1][v]) for s in seeds},
            }
            report["groups"][group] = g
            Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------

RULE_GROUP = "contrastive_2mm"
COMPARATOR = "autoencoder_2mm"
GATE_HIGH, GATE_LOW = 0.80, 0.70  # power gate P on the pairs' mean cross-seed linear R2 (from the simulation)


def gate(r2, n):
    """Gate P: what a miss can mean at this cross-seed agreement, at the simulated n only. In the simulation (five
    planted parts, two of them reliably found), strong non-Gaussian parts gave 'splits' in 8 of 8 runs at R2 .84, 6 of
    8 at .75 (with curves) and 0 of 16 at .47-.53; mildly skewed parts never did."""
    n_sim = N_TRAIN + N_VAL + N_TEST
    if abs(n - n_sim) > 0.1 * n_sim:
        return f"the gate is not calibrated at n = {n} (simulated at {n_sim})"
    if r2 >= GATE_HIGH:
        return "a miss is evidence against strongly non-Gaussian parts (heavy tails or two modes)"
    if r2 >= GATE_LOW:
        return "a miss is weak evidence"
    return "the test cannot see: a miss means nothing"


def mean_cross_r2(group):
    return float(np.mean([e["cross_r2"] for g in group["views"].values() for e in g["pairs"].values()]))


def counts(group, design=RULE_DESIGN):
    """view -> {pair: count} for one group of codes under one design."""
    return {view: {p: e[design]["ica_count"] for p, e in g["pairs"].items()} for view, g in group["views"].items()}


def verdict_r(c):
    """Rule R from view -> {pair: count}: the components every pair of seeds reproduces in both views."""
    floor = min(min(v.values()) for v in c.values())
    if floor >= 1:
        return floor, "splits"
    if all(max(v.values()) >= 1 for v in c.values()):
        return floor, "partly"
    return floor, "no split"


def sim_table(sim):
    """Per simulated cell: how often every pair reproduced at least one component (rule R's 'splits' in one view),
    the mean count per pair, and what the reproduced components were."""
    rows = []
    for cell in sim["cells"]:
        flat = [p for r in cell["runs"] for p in r["pairs"]]
        rows.append({
            "kind": cell["kind"], "noise": cell["noise"], "harmonic": cell["harmonic"], "design": cell["design"],
            "planted": cell["planted"], "runs": len(cell["runs"]),
            "splits": float(np.mean([r["min_count"] >= 1 for r in cell["runs"]])),
            "count": float(np.mean([p["ica_count"] for p in flat])),
            "recovered": float(np.mean([p["recovered"] for p in flat])),
            "curves": float(np.mean([p.get("curves", 0) for p in flat])),
            "false": float(np.mean([p["false"] for p in flat])),
            "gap": float(np.mean([p["ica_mcc"] - p["rotation_mean"] for p in flat])),
            "cross_r2": float(np.mean([p["cross_r2"] for p in flat])),
        })
    return rows


def rules(path, sim_path, summary_path=None):
    score = json.loads(Path(path).read_text())
    sim = json.loads(Path(sim_path).read_text())
    lines = [f"Stage 182: ICA components reproduced across seeds (rules in causal/stage182/NOTES.md); score {path}"]
    lines.append("")
    lines.append("The simulation at the bank's n (design, kind, noise, curve weight: share of runs where every pair "
                 "reproduced >= 1 component; mean count per pair; per pair, planted sources recovered / curves / "
                 "neither; ICA's matched |rho| over the rotations'; cross-seed R2):")
    for r in sim_table(sim):
        lines.append(f"  {r['design']:6s} {r['kind']:6s} noise {r['noise']:.1f} curves {r['harmonic']:.1f}: "
                     f"splits {r['splits']:.2f} of {r['runs']}; count {r['count']:.2f}; {r['recovered']:.2f} of "
                     f"{r['planted']} / {r['curves']:.2f} / {r['false']:.2f}; gap {r['gap']:+.3f}; "
                     f"cross R2 {r['cross_r2']:.2f}")
    lines.append("")
    groups = score["groups"]
    for name, group in groups.items():
        c = counts(group)
        floor, verdict = verdict_r(c)
        tag = "RULE R" if name == RULE_GROUP else "described"
        r2 = mean_cross_r2(group)
        n = group["subjects"]["train"] + group["subjects"]["heldout"]
        lines.append(f"{name} ({tag}): {verdict} (every pair, both views: {floor} component(s)); gate P: mean "
                     f"cross-seed R2 {r2:.2f}, so {gate(r2, n)}; subjects "
                     f"{group['subjects']['train']} + {group['subjects']['heldout']}")
        for view, g in group["views"].items():
            for p, e in g["pairs"].items():
                h, s = e[RULE_DESIGN], e[OTHER_DESIGN]
                top = ", ".join(f"{v:.2f}" for v in h["assignments"][0]["ica"][:3])
                lines.append(f"  {view:5s} seeds {p:5s}: count {h['ica_count']} (assignments "
                             f"{h['assignments'][0]['ica_count']}, {h['assignments'][1]['ica_count']}; PCA "
                             f"{h['pca_count']}); top matched |rho| {top} against threshold {h['threshold']:.2f}; "
                             f"ICA {h['ica_mcc']:.3f} against rotations {h['rotation_mean']:.3f}; "
                             f"'same' design count {s['ica_count']}; cross R2 {e['cross_r2']:.2f}")
            w = "; ".join(f"seed {k}: {v['ica_count']}" for k, v in g["within"].items())
            lines.append(f"  {view:5s} within one seed (its own two halves): {w}")
            shapes = []
            for k, v in g["profile"].items():
                ek = np.asarray(v["excess_kurtosis"])
                shapes.append(f"seed {k}: {int((np.abs(ek) > 1).sum())} of {v['k']} beyond |1| (largest "
                              f"{ek[0]:+.1f}, skew {v['skewness'][0]:+.1f})")
            lines.append(f"  {view:5s} component shape, excess kurtosis: " + "; ".join(shapes))
    if RULE_GROUP in groups and COMPARATOR in groups:
        a, b = verdict_r(counts(groups[RULE_GROUP]))[0], verdict_r(counts(groups[COMPARATOR]))[0]
        lines.append("")
        lines.append(f"described, contrastive against autoencoder (components every pair reproduces in both views): "
                     f"{a} against {b}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)


def merge(out, paths):
    cells, base = [], None
    for p in paths:
        d = json.loads(Path(p).read_text())
        base = base or d["settings"]
        cells += d["cells"]
    Path(out).write_text(json.dumps({"settings": base, "parts": [str(p) for p in paths], "cells": cells}, indent=1))
    print(f"merged {len(cells)} cells into {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("out")
    s.add_argument("--reps", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--rotations", type=int, default=ROTATIONS)
    s.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    c = sub.add_parser("score")
    c.add_argument("out")
    c.add_argument("--exports20", required=True)
    c.add_argument("--ae20", required=True)
    c.add_argument("--exports1")
    c.add_argument("--rotations", type=int, default=ROTATIONS)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--sim", required=True)
    r.add_argument("--summary")
    m = sub.add_parser("merge")
    m.add_argument("out")
    m.add_argument("parts", nargs="+")
    a = parser.parse_args()
    if a.command == "simulate":
        simulate(a.out, a.reps, a.seed, a.rotations, tuple(a.kinds))
    elif a.command == "score":
        score(a.out, a, a.rotations)
    elif a.command == "rules":
        rules(a.score, a.sim, a.summary)
    else:
        merge(a.out, a.parts)


if __name__ == "__main__":
    main()
