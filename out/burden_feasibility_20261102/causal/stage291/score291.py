"""Cross-scan predictability of matched and residual blocks. See NOTES.md."""

from itertools import permutations

import code_to_code as metrics
import numpy as np
import paired_inputs as inputs
from paired_inputs import labels, require


def ridge(x, test, y):
    from sklearn.linear_model import RidgeCV

    fit, other = metrics.standardize(x, test)
    model = RidgeCV(alphas=np.logspace(-2, 4, 7), alpha_per_target=True).fit(fit, y)
    return model.predict(other).reshape(len(test), y.shape[1])


def cross_fit(x, y, cov=None, adjust_both=False):
    target = np.empty_like(y, dtype=float)
    pred = np.empty_like(target)
    for held in metrics.fold_list(len(y), seed=290):
        fit = np.setdiff1d(np.arange(len(y)), held)
        xx, yy = x, y
        if cov is not None:
            design = np.column_stack([np.ones(len(y)), cov])

            def remove(a):
                return a - design @ np.linalg.lstsq(design[fit], a[fit], rcond=None)[0]

            yy = remove(y)
            if adjust_both:
                xx = remove(x)
        target[held] = yy[held]
        pred[held] = ridge(xx[fit], xx[held], yy[fit])
    return target, pred


def decompose(codes, train, width=20):
    pcs = {key: inputs.components(x, train, width, whiten=True) for key, x in codes.items()}
    parts, diagnostics = {}, {}
    for shift in range(3):
        for arm, other, step in (("R", "A", shift), ("A", "R", -shift)):
            for i, key in enumerate(labels.LABS[arm]):
                source = labels.LABS[other][(i + step) % 3]
                y = pcs[key]
                common = np.stack(
                    [ridge(x[:train], x[train:], target[:train]) for x, target in zip(codes[source], y)]
                )
                whole = y[:, train:]
                residual = whole - common
                require(np.allclose(common + residual, whole), "decomposition failed")
                for kind, block in (("whole", whole), ("predicted", common), ("residual", residual)):
                    parts.setdefault((arm, kind, shift), []).append(block)
                diagnostics[f"{key}_from_{source}"] = {
                    "prediction_r2": [metrics.pooled(t, p) for t, p in zip(whole, common)],
                    "mean_variance": {
                        k: x.var(axis=1).mean(axis=1).tolist()
                        for k, x in zip(("whole", "predicted", "residual"), (whole, common, residual))
                    },
                }
    return parts, diagnostics


def transfer(blocks, counts, acquisition=None):
    """First entry is the observed score, remaining entries use common bootstrap counts."""
    result = {}
    for key, flip in (("S", 0), ("X", 1)):
        for v, view in enumerate(labels.VIEWS):
            scores = []
            for i, j in permutations(range(3), 2):
                x, y = blocks[i][v], blocks[j][v ^ flip]
                if acquisition is None:
                    t, p = cross_fit(x, y)
                else:
                    rows, cov = acquisition
                    t, p = cross_fit(x[rows], y[rows], cov, adjust_both=True)
                samples = [] if counts is None else metrics.boot_pooled(t, p, counts)
                scores.append(np.r_[metrics.pooled(t, p), samples])
            result[key + "_" + view] = np.mean(scores, axis=0)
        result[key] = (result[key + "_T1"] + result[key + "_FLAIR"]) / 2
    result["S_minus_X"] = result["S"] - result["X"]
    require(all(np.isfinite(x).all() for x in result.values()), "nonfinite transfer")
    return result


def interval(x):
    return {"r2": float(x[0]), "ci": np.percentile(x[1:], [2.5, 97.5]).tolist()}


def rule(stats):
    average = {arm: {k: np.mean([s[k] for s in stats[arm]], axis=0) for k in ("S", "X")} for arm in ("R", "A")}
    delta = average["R"]["X"] - average["A"]["X"]
    shifts = [float(r["X"][0] - a["X"][0]) for r, a in zip(stats["R"], stats["A"])]
    verdict = "unresolved"
    if min(v["S"][0] for v in average.values()) >= 0.05:
        for sign, arm in ((1, "R"), (-1, "A")):
            advantage = sign * delta
            x = average[arm]["X"]
            if (
                advantage[0] >= 0.03
                and interval(advantage)["ci"][0] > 0
                and x[0] >= 0.05
                and interval(x)["ci"][0] > 0
                and min(sign * d for d in shifts) > 0
            ):
                verdict = arm + " higher"
        lo, hi = interval(delta)["ci"]
        if lo >= -0.03 and hi <= 0.03 and verdict == "unresolved":
            verdict = "similar"
    return dict(
        verdict=verdict,
        D=interval(delta),
        pairing_differences=shifts,
        residual={a: {k: interval(v) for k, v in s.items()} for a, s in average.items()},
    )


def describe(parts, groups, acq, train):
    import adni_anchors as anchors

    rows, cov = acq
    cases = {a + "_" + k: b for (a, k, s), b in parts.items() if s == 0}
    acquisition = {}
    for key, blocks in cases.items():
        acquisition[key] = float(
            np.median([np.mean([metrics.pooled(*cross_fit(x[rows], cov)) for x in block]) for block in blocks])
        )
    features = []
    for g in groups:
        use = g.rows >= train
        idx = g.rows[use] - train
        adjust = None if g.cov is None else g.cov[use]
        scores = {}
        for key, blocks in cases.items():
            scores[key] = np.median(
                [
                    np.mean([anchors.r2(*cross_fit(x[idx], g.y[use], adjust)) for x in block], axis=0)
                    for block in blocks
                ],
                axis=0,
            )
        for j, (name, family) in enumerate(zip(g.names, g.families)):
            features.append(
                dict(name=name, family=family, held=len(idx), scores={k: float(v[j]) for k, v in scores.items()})
            )
    families = {
        f: {k: float(np.mean([r["scores"][k] for r in features if r["family"] == f])) for k in cases}
        for f in sorted({r["family"] for r in features})
    }
    return dict(features=features, family_means=families, acquisition_r2=acquisition, acquisition_n=len(rows))


def analyse(codes, groups, acq, train, width=20, draws=1000):
    parts, diagnostics = decompose(codes, train, width)
    n = len(next(iter(codes.values()))[0]) - train
    indices = np.random.default_rng(290).integers(n, size=(draws, n))
    counts = np.stack([np.bincount(row, minlength=n) for row in indices])
    stats = {}
    details = {}
    adjusted = {}
    for arm in ("R", "A"):
        stats[arm] = []
        for kind in ("whole", "predicted", "residual"):
            for shift in range(1 if kind == "whole" else 3):
                blocks = parts[arm, kind, shift]
                values = transfer(blocks, counts)
                details[f"{arm}_{kind}_{shift}"] = {k: interval(v) for k, v in values.items()}
                if kind == "residual":
                    stats[arm].append(values)
                    if shift == 0:
                        adjusted[arm] = {k: float(v[0]) for k, v in transfer(blocks, None, acq).items()}
    report = rule(stats)
    d_adj = adjusted["R"]["X"] - adjusted["A"]["X"]
    report.update(
        adjusted_D=d_adj,
        adjusted=adjusted,
        acquisition_sensitive=d_adj * report["pairing_differences"][0] < 0,
        transfer=details,
        decomposition=diagnostics,
    )
    report.update(describe(parts, groups, acq, train))
    return report


if __name__ == "__main__":
    args = inputs.arguments()
    codes, groups, acq, _, meta = inputs.load(args)
    inputs.save(args, meta, analyse(codes, groups, acq, meta["subjects"]["train"]))
