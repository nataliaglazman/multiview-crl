"""Stage 188: is the part of each contrastive seed's code that the other seeds do not predict memorised? Torch-free.

Rules in causal/stage188/NOTES.md, written before any ADNI result. For one seed's code in one view, the part the other
seeds' codes (same view) predict is its shared part (RBF kernel ridge, cross-fitted on the training subjects); the rest
is its own part. A part's cross-view agreement is the share of its variance in one view that a ridge map from the other
view predicts, both directions averaged, on the training subjects (cross-fitted) and on new subjects (the validation and
test splits; maps fitted on all training subjects).

  - memorised identity: the own part agrees between the views for training subjects only;
  - real content that only this seed keeps: it agrees for new subjects as well;
  - noise: it agrees for neither.

  python memorisation.py simulate OUT [--reps 8] [--seed 188] [--scenarios noise real memorised both]   # PC
  python memorisation.py score OUT --exports20 DIR --ae20 DIR [--exports1 DIR]                          # cluster
  python memorisation.py rules SCORE --sim SIM [--summary TXT]                                          # PC
  python memorisation.py merge OUT PART...
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, RidgeCV

N_TRAIN, N_VAL, N_TEST = 1121, 275, 156  # the ADNI bank's split
UNITS = 20
FOLDS = 5
SPLIT_SEED = 188
GAMMAS = (0.25, 1.0, 4.0)  # the RBF kernel's scale, times 1 / (input width) on standardized inputs
ALPHAS = (0.03, 0.3, 3.0)
RIDGE_ALPHAS = tuple(np.logspace(-2, 4, 13))
TRAIN_DRAWS = 5  # random sets of training subjects, each as large as the new set, for the training agreement
MEMORISED_SHARE = 0.5  # rule M: at least half of the own part's training agreement is gone on new subjects
QUANTILE = 95
SCENARIOS = ("noise", "real", "memorised", "both")
NULL_SCENARIOS = ("real",)  # no memorisation, and an own part with agreement to lose: its drops set d*
PARTS = ("whole", "shared", "own")
VIEWS = ("T1", "FLAIR")
SEEDS = (42, 1, 2)
SEEDS_1MM = (1, 2)  # seed 42's 1 mm export stays unread: stage 157's confirmation stays blind
RULE_GROUP, CONTROL_GROUP = "contrastive_2mm", "autoencoder_2mm"


# --- the statistic -----------------------------------------------------------------------------------------------------


def fold_labels(n, k=FOLDS, seed=SPLIT_SEED):
    labels = np.arange(n) % k
    np.random.default_rng(seed).shuffle(labels)
    return labels


def standardized(fit, *others):
    """Arrays standardized per column with the first array's mean and SD."""
    mean, sd = fit.mean(0), fit.std(0) + 1e-12
    return [(a - mean) / sd for a in (fit, *others)]


def pooled_r2(y, p):
    """The share of y's variance, pooled over its columns, that p predicts, each centred on its own rows: an offset
    between the fitting and the evaluated subjects is not counted."""
    yc, pc = y - y.mean(0), p - p.mean(0)
    return float(1 - ((yc - pc) ** 2).sum() / (yc**2).sum())


def kernel_model(gamma, alpha, width):
    return KernelRidge(kernel="rbf", gamma=gamma / width, alpha=alpha)


def shared_part(x_train, y_train, x_new, labels):
    """y's part that x predicts (RBF kernel ridge): training rows out of fold, the grid point with the least
    out-of-fold error; new rows from a fit on all training rows."""
    width, best = x_train.shape[1], (np.inf, None, None)
    for g in GAMMAS:
        for a in ALPHAS:
            oof = np.empty_like(y_train)
            for k in range(labels.max() + 1):
                tr, te = labels != k, labels == k
                mu = y_train[tr].mean(0)
                oof[te] = kernel_model(g, a, width).fit(x_train[tr], y_train[tr] - mu).predict(x_train[te]) + mu
            err = float(((y_train - oof) ** 2).sum())
            if err < best[0]:
                best = (err, (g, a), oof)
    _, (g, a), oof = best
    mu = y_train.mean(0)
    new = kernel_model(g, a, width).fit(x_train, y_train - mu).predict(x_new) + mu
    return oof, new, {"gamma": g, "alpha": a}


def agreement(part):
    """One part's agreement between the views within one set of subjects, (2, rows, units): the share of its variance
    in one view that a ridge map from the other view predicts, pooled over units, out of fold within the set (so no
    map learned on one set is read on another); both directions averaged."""
    labels = fold_labels(part.shape[1])
    values = []
    for src, dst in ((0, 1), (1, 0)):
        x, y = part[src], part[dst]
        alpha = float(RidgeCV(alphas=RIDGE_ALPHAS).fit(x, y).alpha_)
        oof = np.empty_like(y)
        for k in range(labels.max() + 1):
            tr, te = labels != k, labels == k
            oof[te] = Ridge(alpha=alpha).fit(x[tr], y[tr]).predict(x[te])
        values.append(pooled_r2(y, oof))
    return float(np.mean(values))


def cross_view(part_train, part_new, draws=TRAIN_DRAWS, seed=SPLIT_SEED):
    """(training, new) agreement of one part: on the new subjects, and on random sets of as many training subjects
    (the mean over `draws` sets), measured the same way."""
    rng = np.random.default_rng(seed)
    m = part_new.shape[1]
    a_train = [agreement(part_train[:, rng.choice(part_train.shape[1], m, replace=False)]) for _ in range(draws)]
    return float(np.mean(a_train)), agreement(part_new)


def decompose(codes, seed, labels):
    """One seed's code, per view, as its whole (standardized on the training subjects), the part the other seeds'
    codes predict and its own part (the rest). codes: seed -> (training (2, n, d), new (2, m, d))."""
    others = [s for s in codes if s != seed]
    train, new = codes[seed]
    parts = {name: (np.empty_like(train), np.empty_like(new)) for name in PARTS}
    hyper, cross_seed = [], []
    for v in range(2):
        y_tr, y_new = standardized(train[v], new[v])
        x_tr, x_new = standardized(np.hstack([codes[s][0][v] for s in others]),
                                   np.hstack([codes[s][1][v] for s in others]))
        p_tr, p_new, h = shared_part(x_tr, y_tr, x_new, labels)
        for name, (a, b) in (("whole", (y_tr, y_new)), ("shared", (p_tr, p_new)), ("own", (y_tr - p_tr, y_new - p_new))):
            parts[name][0][v], parts[name][1][v] = a, b
        hyper.append(h)
        cross_seed.append(pooled_r2(y_new, p_new))
    return parts, {"hyper": hyper, "cross_seed": cross_seed}


def measure(codes, labels):
    """seed -> each part's cross-view agreement among training and among new subjects, its drop, the own part's
    memorised share (the part of its training agreement new subjects do not show) and the cross-seed share (per view,
    new subjects)."""
    out = {}
    for seed in codes:
        parts, info = decompose(codes, seed, labels)
        row = {"cross_seed": info["cross_seed"], "hyper": info["hyper"]}
        for name in PARTS:
            a_tr, a_new = cross_view(*parts[name])
            row[name] = {"train": a_tr, "new": a_new, "drop": a_tr - a_new}
        own = row["own"]
        row["memorised_share"] = (1 - max(own["new"], 0.0) / own["train"]) if own["train"] > 0.05 else float("nan")
        out[str(seed)] = row
    return out


def verdict_m(rows, d_star):
    """Rule M on one group's seeds."""
    drops = [r["own"]["drop"] for r in rows.values()]
    shares = [r["memorised_share"] for r in rows.values()]
    if all(d >= d_star and s >= MEMORISED_SHARE for d, s in zip(drops, shares)):
        return "memorised"
    if all(d < d_star for d in drops):
        return "not memorised"
    return "partly"


def gate_a(rows, d_star):
    """Gate A: the autoencoder's two views come from two networks with no cross-view objective, so its own part has no
    cross-view identity to memorise. If it drops by d* or more in two or more seeds, the drop is not the contrastive
    objective's (for example, the training and new subjects differ)."""
    return sum(r["own"]["drop"] >= d_star for r in rows.values()) <= 1


# --- the simulation (PC) -----------------------------------------------------------------------------------------------

PAIRS = ((0, 0), (0, 1), (1, 1), (2, 3), (4, 4), (5, 6))  # the curves: squares and products of the content


def mixing(rng, latent, units):
    """(latent, units): each latent onto its own orthonormal direction, scaled by 0.6-1.4 (stage 182's)."""
    q, _ = np.linalg.qr(rng.standard_normal((units, latent)))
    return (q * rng.uniform(0.6, 1.4, latent)).T


def harmonics(c):
    h = np.stack([c[:, i] * c[:, j] for i, j in PAIRS], 1)
    return (h - h.mean(0)) / h.std(0)


def simulated_codes(scenario, rng, n_train=N_TRAIN, n_new=N_VAL + N_TEST, units=UNITS, seeds=3, content=12, own=6,
                    view_noise=0.3, curve=0.3, own_scale=0.6, noise=0.3):
    """seed -> (training (2, n_train, units), new (2, n_new, units)). Every seed holds a shared content (each view with
    its own reading noise) through its own map and curves, plus an own part:
      noise      independent draws for the two views, for every subject;
      real       extra content that only this seed holds, shared by the views as the content is;
      memorised  one draw for both views for training subjects, independent draws for new subjects;
      both       half the own part's directions memorised, half real."""
    n = n_train + n_new
    c = rng.standard_normal((n, content))
    seen = [c + view_noise * rng.standard_normal((n, content)) for _ in range(2)]
    extra = rng.standard_normal((n, seeds * own))
    extra_seen = [extra + view_noise * rng.standard_normal(extra.shape) for _ in range(2)]
    codes = {}
    for s in range(seeds):
        w, h, b = mixing(rng, content, units), mixing(rng, len(PAIRS), units), mixing(rng, own, units)
        u = rng.standard_normal((n, own))
        views = []
        for v in range(2):
            real = extra_seen[v][:, s * own:(s + 1) * own]
            memorised = u.copy()
            if v == 1:
                memorised[n_train:] = rng.standard_normal((n_new, own))
            independent = rng.standard_normal((n, own))
            o = {"noise": independent, "real": real, "memorised": memorised,
                 "both": np.hstack([memorised[:, :own // 2], real[:, own // 2:]])}[scenario]
            views.append(seen[v] @ w + curve * harmonics(seen[v]) @ h + own_scale * o @ b
                         + noise * rng.standard_normal((n, units)))
        z = np.stack(views)
        codes[s] = (z[:, :n_train], z[:, n_train:])
    return codes


def summary_line(label, rows):
    """Means over the rows (seeds, pooled over runs) of the numbers the rule and the description use."""
    m = lambda f: float(np.nanmean([f(r) for r in rows]))  # noqa: E731
    return (f"{label}: own {m(lambda r: r['own']['train']):.3f} -> {m(lambda r: r['own']['new']):.3f} "
            f"(drop {m(lambda r: r['own']['drop']):+.3f}, memorised share {m(lambda r: r['memorised_share']):.2f}); "
            f"shared {m(lambda r: r['shared']['train']):.3f} -> {m(lambda r: r['shared']['new']):.3f}; "
            f"whole {m(lambda r: r['whole']['train']):.3f} -> {m(lambda r: r['whole']['new']):.3f}; "
            f"cross-seed {m(lambda r: np.mean(r['cross_seed'])):.2f}")


def simulate(out, reps, seed, scenarios):
    rng = np.random.default_rng(seed)
    labels = fold_labels(N_TRAIN)
    result = {"settings": {"reps": reps, "seed": seed, "n_train": N_TRAIN, "n_new": N_VAL + N_TEST, "units": UNITS,
                           "folds": FOLDS, "gammas": GAMMAS, "alphas": ALPHAS}, "cells": []}
    for scenario in scenarios:
        t, runs = time.time(), []
        for _ in range(reps):
            runs.append(measure(simulated_codes(scenario, rng), labels))
        result["cells"].append({"scenario": scenario, "runs": runs})
        rows = [r for run in runs for r in run.values()]
        print(summary_line(f"{scenario:9s}", rows) + f"  ({time.time() - t:.0f} s)", flush=True)
        Path(out).write_text(json.dumps(result, indent=1))
    print(f"SIMULATED {out}")


def d_star(sim):
    """The 95th percentile, over the runs of the null scenario (real own content, no memorisation), of each run's
    largest own-part drop over its seeds: family-wise, as rule M reads all three seeds at once. The noise scenario is
    left out: its own part has no agreement to lose, so its drops are near 0 and would pull d* down."""
    tops = [max(r["own"]["drop"] for r in run.values()) for cell in sim["cells"] if cell["scenario"] in NULL_SCENARIOS
            for run in cell["runs"]]
    return float(np.percentile(tops, QUANTILE))


def merge(out, paths):
    cells, settings = [], None
    for p in paths:
        d = json.loads(Path(p).read_text())
        settings = settings or d["settings"]
        cells += d["cells"]
    Path(out).write_text(json.dumps({"settings": settings, "parts": [str(p) for p in paths], "cells": cells}, indent=1))
    print(f"merged {len(cells)} cells into {out}")


# --- score (cluster, CPU) ----------------------------------------------------------------------------------------------


def code_paths(a):
    """group -> {seed: path}: the rule's 2 mm contrastive codes, the 2 mm autoencoder (gate A) and the described 1 mm
    contrastive pair (stage 182's)."""
    groups = {
        RULE_GROUP: {s: f"{a.exports20}/adni_n4_96_codebatch_predict1_c20_20k_j3_s{s}.npz" for s in SEEDS},
        CONTROL_GROUP: {s: f"{a.ae20}/ae96_u20_s{s}/trained.npz" for s in SEEDS},
    }
    if a.exports1:
        groups["contrastive_1mm"] = {
            s: f"{a.exports1}/adni_n4_192_codebatch_predict1_c20_20k_j6_s{s}.npz" for s in SEEDS_1MM}
    return groups


def load_group(paths):
    """seed -> (training (2, n, d), new (2, m, d)), after checking every seed has the same subjects in one order."""
    out, ids = {}, None
    for seed, path in paths.items():
        d = np.load(path)
        these = (d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str))
        if ids is None:
            ids = these
        elif not (np.array_equal(ids[0], these[0]) and np.array_equal(ids[1], these[1])):
            raise SystemExit(f"{path}: its subjects differ from seed {next(iter(paths))}'s")
        new = np.concatenate([d["code_val"], d["code_test"]], axis=1)
        out[seed] = (np.asarray(d["code_train"], dtype=np.float64), np.asarray(new, dtype=np.float64))
    return out, (len(ids[0]), len(ids[1]))


def seed_line(label, r):
    o, s, w = r["own"], r["shared"], r["whole"]
    return (f"{label}: own {o['train']:.3f} -> {o['new']:.3f} (drop {o['drop']:+.3f}, memorised share "
            f"{r['memorised_share']:.2f}); shared {s['train']:.3f} -> {s['new']:.3f}; whole {w['train']:.3f} -> "
            f"{w['new']:.3f}; cross-seed T1 {r['cross_seed'][0]:.2f} FLAIR {r['cross_seed'][1]:.2f}")


def score(out, a):
    labels = fold_labels(N_TRAIN)
    result = {"folds": FOLDS, "split_seed": SPLIT_SEED, "groups": {}}
    for group, paths in code_paths(a).items():
        codes, (n_train, n_new) = load_group(paths)
        if n_train != N_TRAIN:
            raise SystemExit(f"{group}: {n_train} training subjects, not the bank's {N_TRAIN}")
        t = time.time()
        rows = measure(codes, labels)
        result["groups"][group] = {"subjects": {"train": n_train, "new": n_new}, "seeds": rows}
        for seed, r in rows.items():
            print(seed_line(f"{group} seed {seed}", r), flush=True)
        print(f"{group}: {time.time() - t:.0f} s", flush=True)
        Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}")


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def rules(path, sim_path, summary_path=None):
    score_ = json.loads(Path(path).read_text())
    sim = json.loads(Path(sim_path).read_text())
    ds = d_star(sim)
    lines = [f"Stage 188: is each contrastive seed's own part memorised? (rules in causal/stage188/NOTES.md); {path}", "",
             f"The simulation at the bank's n: d* = {ds:.3f} (the {QUANTILE}th percentile, over the runs without "
             f"memorisation (scenarios {', '.join(NULL_SCENARIOS)}), of each run's largest own-part drop over its seeds)."
             f" Per scenario, rule M's verdicts over runs, then means over seeds:"]
    for cell in sim["cells"]:
        verdicts = [verdict_m(run, ds) for run in cell["runs"]]
        counts = ", ".join(f"{v} {verdicts.count(v)}" for v in ("memorised", "partly", "not memorised"))
        lines.append(f"  {cell['scenario']:9s} ({len(verdicts)} runs: {counts})")
        lines.append("    " + summary_line("means", [r for run in cell["runs"] for r in run.values()]))
    lines.append("")
    groups = score_["groups"]
    gate = gate_a(groups[CONTROL_GROUP]["seeds"], ds) if CONTROL_GROUP in groups else None
    for group, g in groups.items():
        verdict = verdict_m(g["seeds"], ds)
        if group == RULE_GROUP:
            tag = "RULE M" + ("" if gate in (True, None) else ", unresolved: gate A fails")
        elif group == CONTROL_GROUP:
            tag = f"gate A {'passes' if gate else 'fails'}"
        else:
            tag = "described"
        lines.append(f"{group} ({tag}): {verdict}; subjects {g['subjects']['train']} + {g['subjects']['new']}")
        for seed, r in g["seeds"].items():
            lines.append("  " + seed_line(f"seed {seed}", r))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("out")
    s.add_argument("--reps", type=int, default=8)
    s.add_argument("--seed", type=int, default=SPLIT_SEED)
    s.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    c = sub.add_parser("score")
    c.add_argument("out")
    c.add_argument("--exports20", required=True)
    c.add_argument("--ae20", required=True)
    c.add_argument("--exports1")
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--sim", required=True)
    r.add_argument("--summary")
    m = sub.add_parser("merge")
    m.add_argument("out")
    m.add_argument("parts", nargs="+")
    a = parser.parse_args()
    if a.command == "simulate":
        simulate(a.out, a.reps, a.seed, tuple(a.scenarios))
    elif a.command == "score":
        score(a.out, a)
    elif a.command == "rules":
        rules(a.score, a.sim, a.summary)
    else:
        merge(a.out, a.parts)


if __name__ == "__main__":
    main()
