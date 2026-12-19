"""Stage 269. Read anatomy from the same E512 layer with three representations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

import kernel269 as K
import score268 as S

C = S.C
ARMS = ("raw", "direction", "magnitude")
PAIRS = (("direction", "raw"), ("magnitude", "raw"), ("direction", "magnitude"))


def pooled(arr):
    """Seeds x views x ... x measures. Preserve each bootstrap draw."""
    return np.median(arr.mean(axis=1), axis=0).mean(axis=-1)


def check(result):
    if result["subjects"] != {"train": 710, "heldout": 272} or result["measures"] != 253:
        raise ValueError("Unexpected anatomy sample")
    for table, n in S.COUNTS.items():
        if result[table]["readable"] != n:
            raise ValueError(f"Unexpected {table} measure count")
        for step, expected in S.BASE[table].items():
            p = result[table][step]["original"]
            if not np.isfinite(p) or abs(p - expected) > 0.0005:
                raise ValueError(f"{step} {table} original readout {p} differs from {expected}")


def baseline(reps, rows, y, folds, n_train, result, pool):
    """Reproduce the image screen and old raw scores before evaluating any new probe."""

    def original(key):
        label, v = key
        x = np.vstack([part[v] for part in reps[label][3:]])[rows].astype(float)
        _, pred = C.RC.cross_predict(x, y, folds, standardize_y=False)
        sub = slice(None) if label == "image" else slice(n_train, None)
        return key, S.A.r2(y[sub], pred["kernel"][sub])

    scores = dict(pool.map(original, [(label, v) for label in reps for v in range(2)]))
    mask = np.maximum(scores["image", 0], scores["image", 1]) >= C.W.READABLE
    for (table, _), selected in zip(C.TABLES, np.split(mask, 2)):
        result[table] = {"readable": int(selected.sum())}
        for step in S.STEPS:
            a = np.array([[scores[f"{step}_s{s}", v] for v in range(2)] for s in S.P.SEEDS])
            part = np.split(a, 2, axis=-1)[0 if table == "whole" else 1]
            result[table][step] = {"original": float(pooled(part[..., selected]))}
    check(result)
    return mask


def interval(values):
    return C.summary(values[0], values[1:])


def describe(arr, picks):
    """Row 0 is the observed score. The other rows are subject resamples."""
    summary = interval(pooled(arr))
    points = arr[:, :, 0, :]
    summary["view"] = {v: float(np.median(points[:, i], 0).mean()) for i, v in enumerate(C.VIEWS)}
    summary["seed"] = {f"s{s}": float(points[i].mean()) for i, s in enumerate(S.P.SEEDS)}
    for i, (name, grid) in enumerate((("gamma", K.GAMMAS), ("alpha", K.ALPHAS))):
        choices = picks[..., i, :]
        summary[name] = {
            "low": int((choices == 0).sum()),
            "high": int((choices == len(grid) - 1).sum()),
            "total": int(choices.size),
        }
    return summary


def aggregate(result, scores):
    start = 0
    for table, _ in C.TABLES:
        row = result[table]
        cols = slice(start, start + row["readable"])
        start = cols.stop
        means = {}
        for step in S.STEPS:
            for arm in ARMS:
                data = [[scores[step, s, v, arm] for v in range(2)] for s in S.P.SEEDS]
                arr, picks = [np.array([[pair[i][..., cols] for pair in group] for group in data]) for i in (0, 1)]
                row[step][arm] = describe(arr, picks)
                means[step, arm] = pooled(arr)
            for a, b in PAIRS:
                row[step][f"{a}_minus_{b}"] = interval(means[step, a] - means[step, b])
        row["earlier"] = {arm: interval(means["10k", arm] - means["20k", arm]) for arm in ARMS}


def score(adni):
    # Initialise the original reader's Torch dependencies before starting worker threads.
    import panel_check  # noqa: F401

    reps, ids = S.inputs(adni)
    print("Verified six E512 exports against bank")
    anchors = adni / "stage105/anchors.csv"
    values, near, _ = S.A.load_anchors(anchors, manifest=adni / "bank_n4_64/manifest.csv")
    raw, cols, _ = S.SM.raw_measures(anchors, adni / "stage138/freesurfer.csv")
    _, rt, rh, xt, xh, _, _ = S.O.table(raw, cols, *ids, set(values).intersection(near))
    result = {"subjects": {"train": len(rt), "heldout": len(rh)}, "measures": xt.shape[1]}
    rows = np.r_[rt, len(ids[0]) + rh]
    y_all = np.hstack([np.vstack(S.O.own(xt, xh, k)[:2]) for _, k in C.TABLES])
    folds = C.T.fold_list(len(rows))
    if len(folds) != 5 or not np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(rows))):
        raise ValueError("Expected five disjoint folds covering all rows")
    counts = C.counts_of(S.A.boot_indices(len(rh), seed=181), len(rh))
    if counts.shape != (1000, 272):
        raise ValueError("Unexpected resampling scheme")
    with ThreadPoolExecutor(max_workers=12) as pool:
        mask = baseline(reps, rows, y_all, folds, len(rt), result, pool)
        print("Image screen and four original scores reproduced")
        y = y_all[:, mask]
        held = y[len(rt) :]
        designs = {}
        for step in S.STEPS:
            for seed in S.P.SEEDS:
                train, new = reps[f"{step}_s{seed}"][3:]
                for v in range(2):
                    for arm, x in K.inputs(train[v], new[v]).items():
                        designs[step, seed, v, arm] = x[rows]

        def direct(key):
            pred, picks = K.predict(designs[key], y, folds)
            p = pred[len(rt) :]
            scores = np.vstack((S.A.r2(held, p), C.boot_r2(held, p, counts)))
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite readout")
            return key, (scores, picks)

        scores = {}
        for key, value in pool.map(direct, designs):
            scores[key] = value
            if len(scores) % 6 == 0:
                print(f"Direct fits {len(scores)} / {len(designs)}")
    aggregate(result, scores)
    return result


def report(result):
    check(result)
    lines = [
        "Stage 269. Direct Gaussian kernel ridge, held-out anatomy R²",
        "710 / 272 people. Paired 95% intervals over 1,000 subject resamples.",
    ]
    for table, n in S.COUNTS.items():
        row = result[table]
        lines.append(f"\n{table} ({n} measures)")
        for step in S.STEPS:
            r = row[step]
            lines.append(f"{step}    previous two-stage raw {r['original']:.5f}")
            for arm in ARMS:
                item = r[arm]
                details = "  ".join(
                    f"{key} {val:.5f}" for group in ("view", "seed") for key, val in item[group].items()
                )
                lines.append(f"    {arm} {S.interval(item)}  {details}")
            for a, b in PAIRS:
                d = r[f"{a}_minus_{b}"]
                lines.append(f"    {a} minus {b} {S.interval(d)}  {S.verdict(d)}")
            lines.append("    Magnitude interval above zero " + ("yes" if r["magnitude"]["lo"] > 0 else "no"))
        for arm, d in row["earlier"].items():
            lines.append(f"10k minus 20k {arm} {S.interval(d)}  {S.verdict(d)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adni", type=Path)
    source.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.read:
        print(report(json.loads(args.read.read_text())), end="")
    else:
        dest = args.adni / "stage269"
        result = score(args.adni)
        text = report(result)
        with (dest / "score.json").open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
        with (dest / "rules.txt").open("x") as f:
            f.write(text)
        print("SCORE 269 complete")
