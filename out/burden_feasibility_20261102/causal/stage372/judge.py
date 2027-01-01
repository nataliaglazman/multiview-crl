"""Join frozen per-run scores to archived outcomes only after all models are scored."""
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

D = Path(__file__).resolve().parents[2]
S = Path(__file__).resolve().parent
GROUPS = ("recipe", "aninfonce", "euc")
VIEWS = ("T1", "FLAIR")
# Lower is the predicted direction for these metrics. Negative cosine reverses higher agreement.
METRICS = ("volume", "eight", "separate_channels", "scan_covariance", "minus_entropy", "negative_cosine")
N = 1000


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def roster():
    for group in GROUPS:
        seeds = ([42, 2, 3, 4, 5] if group == "recipe" else []) + list(range(6, 16))
        for seed in seeds:
            yield group, seed, f"{group}_{seed}"


def collect():
    """Build all image-only scores first. Width, views and sample identities are fixed."""
    rows, codes, manifest = {}, {}, {}
    paths = {p.stem: p for p in (S / "blind").glob("*.npz")}
    missing = [name for _, _, name in roster() if name not in paths]
    if missing:
        raise RuntimeError(f"Still missing {len(missing)} score files. Outcomes have not been opened.")
    seen = set()
    for group, seed, name in roster():
        path = paths[name]
        with np.load(path) as a:
            assert a["program"] == digest(S / "volume.py")
            checkpoint = str(a["model"])
            assert checkpoint not in seen
            seen.add(checkpoint)
            z, scores = a["z"].astype(float), a["metrics"]
            assert scores.shape == (2, N, 4) and a["ratios"].min() > 0
            assert z.shape == (2, N, 8) and a["residual_error"].max() < .05
            u = z / np.linalg.norm(z, axis=-1, keepdims=True)
            log_mass = np.array([7 * np.log2(cKDTree(view).query(view, k=6)[0][:, -1]) for view in u])
            minus_entropy = scores[:, :, 0] - log_mass
            neg_cos = np.broadcast_to(-(u[0] * u[1]).sum(1), (2, N))
            all_scores = np.concatenate([scores, minus_entropy[..., None], neg_cos[..., None]], axis=2)
            assert np.isfinite(all_scores).all()
            rows[name] = all_scores
            codes[name] = a["raw"].astype(float)
            manifest[name] = dict(checkpoint=checkpoint, scores=digest(path), program=str(a["program"]),
                                  min_ratio=a["ratios"].min((0, 1)).tolist(),
                                  residual_max_error=a["residual_error"].tolist(),
                                  batch=int(a["batch"]), torch_version=str(a["torch_version"]))
    assert len(rows) == 35
    (S / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (S / "scores_before_join.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "scan", *METRICS])
        for name, row in rows.items():
            for view, x in zip(VIEWS, row.mean(1)):
                w.writerow([name, view, *x])
    return rows, codes, manifest


def verify_replays(manifest):
    replays = json.loads((S / "replay.json").read_text())
    assert set(manifest) == set(replays)
    for name, info in replays.items():
        for key in ("checkpoint", "scores"):
            assert info[key] == manifest[name][key]
        if info["score_vs_archive"] > .001:
            for key in ("tf32_vs_archive", "fp32_vs_score", "fp32_b16_vs_score"):
                assert 0 <= info[key] <= .001, (name, key)
    return replays


def outcomes(codes, manifest):
    replays = verify_replays(manifest)
    refs = {g: json.loads((D / f"causal/stage116/main8{g}.json").read_text()) for g in GROUPS}
    main = json.loads((D / "causal/stage347/a.json").read_text())
    labels, errors, strengths, rechecked = {}, {}, {}, {}
    for group, seed, name in roster():
        if group == "recipe":
            item = main[f"m8_s{seed}"]
            if 6 <= seed <= 15:
                assert item["holds_kernel"] == refs[group][f"main8recipe_s{seed}"]["holds_kernel"]
        else:
            item = refs[group][f"main8{group}_s{seed}"]
        path = D.parents[1] / item["path"]
        assert path.resolve() == (D / "causal" / replays[name]["source"]).resolve()
        assert digest(D / "runs" / path.stem / "model.pt") == manifest[name]["checkpoint"]
        with np.load(path, allow_pickle=False) as a:
            ref = np.stack([a["emb_view1"], a["emb_view2"]]).astype(float)
        assert ref.shape == codes[name].shape
        errors[name] = float((np.sqrt(((codes[name] - ref) ** 2).mean(1)) / ref.std(1)).max())
        assert abs(errors[name] - replays[name]["score_vs_archive"]) < 1e-10
        strengths[name] = min(min(item[v]["kernel"]) for v in VIEWS)
        labels[name] = strengths[name] >= .4
        assert labels[name] == item["holds_kernel"]
        if errors[name] > .001:
            # Outcomes only. Repeat the existing readout on the actual scoring pass.
            sys.path.insert(0, str(D / "causal/stage96"))
            import nonlinear_complete
            with np.load(path, allow_pickle=False) as a:
                own = a["z_own"].astype(float)
            tests = [nonlinear_complete.readouts(c, own)["kernel"] for c in codes[name]]
            weakest = min(map(min, tests))
            assert np.isfinite(tests).all() and (weakest >= .4) == labels[name]
            rechecked[name] = dict(archive=[item[v]["kernel"] for v in VIEWS], fp32=tests,
                                   weakest_archive=strengths[name], weakest_fp32=weakest)
    (S / "rechecked.json").write_text(json.dumps(rechecked, indent=2, allow_nan=False) + "\n")
    return labels, errors, strengths


def wins(x, y):
    """Last axis indexes models. Smaller scores are expected among passes."""
    d = x[..., y, None] - x[..., None, ~y]
    return ((d < 0) + 0.5 * (d == 0)).sum((-2, -1))


def exact(x, y, groups):
    """Exact conditional randomization test. Only pairs within a group count."""
    dist, observed, pairs = np.zeros(1), 0., 0
    for group in np.unique(groups):
        z, yes = x[groups == group], y[groups == group]
        pairs += int(yes.sum() * (~yes).sum())
        observed += float(wins(z, yes))
        if yes.all() or not yes.any():
            continue
        # Sum each complete model's wins over all others, then remove pass-pass comparisons.
        ranked = ((z[:, None] < z) + .5 * (z[:, None] == z)).sum(1)
        comb = np.array(list(itertools.combinations(range(len(z)), int(yes.sum()))))
        local = ranked[comb].sum(1) - .5 * yes.sum() ** 2
        dist = (dist[:, None] + local).ravel()
    if not pairs:
        return None
    return dict(auc=observed / pairs, wins=observed, pairs=pairs, p=float((dist >= observed).mean()),
                p_two_sided=float((abs(dist - pairs/2) >= abs(observed - pairs/2)).mean()),
                permutations=len(dist))


def triples(x, y):
    idx = np.array(list(itertools.combinations(range(len(y)), 3)))
    idx = idx[y[idx].any(1)]
    selected = x[idx] == x[idx].min(1, keepdims=True)
    is_pass = y[idx]
    expected = (selected * is_pass).sum(1) / selected.sum(1)
    mixed = ~is_pass.all(1)
    return dict(n=len(idx), wins=float(expected.sum()), random=float(is_pass.mean()),
                mixed=int(mixed.sum()), mixed_wins=float(expected[mixed].sum()),
                mixed_random=float(is_pass[mixed].mean()))


def assess(values, y, hardware, names):
    # Shape: run, view, person. Bootstrap people jointly across models and views.
    z = values.mean(1)
    x = z.mean(1)
    all_runs = np.zeros(len(y))
    primary = exact(x, y, all_runs)
    npairs = primary["pairs"]

    def auc(a):
        return (wins(a, y) / npairs).tolist()

    rng = np.random.default_rng(372)
    weights = rng.multinomial(N, np.full(N, 1/N), size=1000) / N
    resampled = np.array(auc(weights @ z.T))
    # Conditional on counts of successes and failures. A descriptive model bootstrap.
    pos, neg = x[y], x[~y]
    c = rng.choice(pos, size=(10000, len(pos)))
    f = rng.choice(neg, size=(10000, len(neg)))
    d = c[:, :, None] - f[:, None, :]
    boot = ((d < 0) + .5 * (d == 0)).mean((1, 2))
    leave = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        leave.append(float(wins(x[keep], y[keep]) / (sum(y[keep]) * sum(~y[keep]))))
    out = dict(primary, within=exact(x, y, hardware),
               hardware={g: exact(x[hardware == g], y[hardware == g], all_runs[hardware == g])
                         for g in np.unique(hardware)},
               by_view=auc(values.mean(2).T),
               by_half=auc(np.array([s.mean(1) for s in np.split(z, 2, axis=1)])),
               people_range=np.quantile(resampled, [.025, .975]).tolist(),
               models_range=np.quantile(boot, [.025, .975]).tolist(),
               leave_one=[min(leave), max(leave)], triples=triples(x, y),
               mean_pass=float(pos.mean()), mean_fail=float(neg.mean()),
               order=[names[j] for j in np.argsort(x)])
    return out


def judge():
    rows, codes, manifest = collect()
    labels, errors, strengths = outcomes(codes, manifest)
    groups, report = {}, []
    report.append(f"{len(rows)} unique checkpoints, max RMS in SD across precision settings {max(errors.values()):.3g}. "
                  f"{sum(e > .001 for e in errors.values())} above .001 rechecked at matched precision and reclassified identically.")
    with (S / "by_run.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method", "seed", "complete", "weakest_r2", "volume_t1", "volume_flair", *METRICS])
        for group, seed, name in roster():
            w.writerow([group, seed, int(labels[name]), strengths[name], *rows[name].mean(1)[:, 0],
                        *rows[name].mean((0, 1))])
    for g in GROUPS:
        names = [name for group, _, name in roster() if group == g]
        y = np.array([labels[n] for n in names], bool)
        data = np.stack([rows[n] for n in names])
        hardware = np.array(["A100" if 6 <= int(n.split("_")[1]) <= 15 else "3090" for n in names])
        measures = {key: assess(data[..., j], y, hardware, names) for j,key in enumerate(METRICS)}
        groups[g] = measures
        report.append(f"\n{g}: {y.sum()}/{len(y)} complete. AUC = fraction of pairs ranked correctly")
        for key, a in measures.items():
            report.append(f"{key:20s} {a['wins']:4g}/{a['pairs']:2d}  AUC {a['auc']:.3f}   "
                          f"T1 / FLAIR {a['by_view'][0]:.3f} / {a['by_view'][1]:.3f}   "
                          f"halves {a['by_half'][0]:.3f} / {a['by_half'][1]:.3f}")
        a = measures["volume"]
        report.append(f"Pass / fail means: {a['mean_pass']:.4f} / {a['mean_fail']:.4f}. "
                      f"Exact one-sided p = {a['p']:.5f}, two-sided {a['p_two_sided']:.5f}.")
        report.append(f"Within hardware: {a['within']}. Details: {a['hardware']}")
        report.append("Ascending (+=pass): " + " ".join(n.split("_")[1] + ("+" if labels[n] else "-")
                                                       for n in a["order"]))
        report.append(f"AUC central 95% across resampled people {a['people_range']}, "
                      f"across resampled models {a['models_range']}. Leave-one-model range {a['leave_one']}.")
        report.append(f"Choose by low volume: {a['triples']}. Choose by high cosine: "
                      f"{measures['negative_cosine']['triples']}.")
    a = groups["recipe"]["volume"]
    useful = a["auc"] >= .8 and a["p"] <= .05 and a["within"]["auc"] >= .75
    word = "useful" if useful else "weak" if a["auc"] <= .6 else "uncertain"
    transfer = useful and all(groups[g]["volume"]["auc"] >= .75 for g in GROUPS[1:])
    report.append(f"\nPredeclared verdict: {word}. Transfer criterion met: {transfer}.")
    out = dict(groups=groups, verdict=word, transfer=transfer, replay=errors, labels=labels)
    (S / "result.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    (S / "summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    judge()

