"""Stage 402 follow-up, ADNI side, second of two scripts (rules in RULES.md). CPU, on the cluster.

Reads the 253 FreeSurfer measures, with stage 402's own reader and people, from what collect402.py saved: the codes along
training, the features entering the last layer, and the local task's answers themselves. Writes group results only.

  python read402.py ADNI --seed 1 --out ADNI/stage402/why/s1
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import score402 as s


def table(adni, ids):
    import both304 as reader

    args = argparse.Namespace(manifest=adni / "bank_n4_64/manifest.csv", anchors=adni / "stage105/anchors.csv",
                              freesurfer=adni / "stage138/freesurfer.csv")
    names, rows, y, cov, seed = reader.table("whole", ids, args)
    labels, other, own, _, same = reader.table("own", ids, args)
    if labels != names or not np.array_equal(rows, other) or seed != same:
        raise ValueError("the two tables differ")
    return names, rows, np.column_stack([y, own]), cov, seed


def reference_gap(adni, names, plain, seed):
    """Plain's reading against stage 371's saved one for the same training seed: the largest difference over measures."""
    gaps = []
    for v, view in enumerate(s.VIEWS):
        old = {}
        for chunk in range(18):
            with np.load(adni / f"stage371/parts/bias_R1e_{view}_{chunk}.npz") as d:
                for n, x in zip(d["names"].astype(str), 1 - d["unread"][:, 0].T):
                    old[n] = x[s.SEEDS.index(seed)]
        gaps.append(np.max(np.abs(plain[v] - np.array([old[n] for n in names]))))
    return float(max(gaps))


def read(reps, rows, n_train, y, cov, seed, view):
    """both304.read, line for line, but the predictions are kept: per set of features (point, resamples) x measures, and
    a function that combines two sets' predictions (weights fitted on the training people's held-out-fold predictions)."""
    import adni_anchors as A
    import both304 as reader
    import code_to_code as T
    import core281 as C
    import score260

    predict, folds, held = C.predict_k("wide"), T.fold_list(len(rows)), rows >= n_train
    idx, out, kept = A.boot_indices(int(held.sum()), seed=seed), {}, {}

    def score(ys, guess):
        return np.concatenate([A.r2(ys[held], guess[held])[None], A.boot_r2(ys[held], guess[held], idx).astype(np.float32)])

    for label in reps:
        score260.CURRENT["label"] = label
        ys, pred = C.cross_predict(reader.block(reps[label], view)[rows], y, folds, predict, cov)
        out[label], kept[label] = score(ys, pred["kernel"]), pred["kernel"]

    def stacked(p, q):
        guess = np.empty_like(ys)
        for j in range(ys.shape[1]):
            a = np.column_stack([np.ones(len(rows)), kept[p][:, j], kept[q][:, j]])
            guess[:, j] = a @ np.linalg.lstsq(a[~held], ys[~held, j], rcond=None)[0]
        return score(ys, guess)

    return out, stacked, int(held.sum())


def interval(x):
    return [float(x[0]), *np.quantile(x[1:], [0.025, 0.975]).tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adni", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    with np.load(a.out / "features.npz") as f:
        data = {k: f[k] for k in f.files}
    n, ids = int(data["counts"][0]), data["ids"]
    steps = sorted(int(k.split("_")[-1]) for k in data if k.startswith("code_local_"))
    L, P = f"local_{steps[-1]}", f"plain_{steps[-1]}"
    x = {k[5:]: v for k, v in data.items() if k.startswith("code_")} | {k[3:]: v for k, v in data.items() if k.startswith("pc_")}

    def beside(p, q):
        return np.concatenate([x[p], x[q]], 2)

    x |= {"plain + answers512": beside(P, "answers512"), "plain + plain_other": beside(P, "plain_other"),
          "plain + local": beside(P, L)}
    reps = {k: (k, v.shape[2], None, v[:, :n], v[:, n:]) for k, v in x.items()}
    names, rows, targets, cov, boot = table(a.adni, [ids[:n], ids[n:]])
    masks, scores = s.groups(names), {}
    for v, view in enumerate(s.VIEWS):
        got, stacked, held = read(reps, rows, n, targets, cov, boot, view)
        for q in ("plain_other", "answers", "answers512", L):
            got[f"stack of plain and {q}"] = stacked(P, q)
        for k, z in got.items():
            scores.setdefault(k, []).append(z)
        print(f"[{time.time() - t0:.0f} s] read {view}, {len(reps)} sets of features, {held} people held out", flush=True)
    scores = {k: np.stack(z) for k, z in scores.items()}  # view x (point, resamples) x (whole, own) measures
    if not all(np.isfinite(z).all() for z in scores.values()):
        raise ValueError("nonfinite scores")
    m = len(names)

    def sizes(z):
        """(point, resamples) x (small, large): mean over the four families, then the two scans."""
        return np.mean([z @ (q / q.sum(1, keepdims=True)).T for q in masks.values()], axis=0).mean(0)

    out = dict(seed=a.seed, held=int(held), people=len(rows), ref_gap=reference_gap(a.adni, names, scores[P][:, 0, :m], a.seed))
    out["passed"] = out["ref_gap"] <= 0.001
    for key, cut in (("whole", slice(0, m)), ("own", slice(m, None))):
        by = {k: sizes(z[:, :, cut]) for k, z in scores.items()}

        def gap(p, q):
            d = by[p] - by[q]
            return dict(small=interval(d[:, 0]), large=interval(d[:, 1]))

        res = dict(r2={k: by[k][0].tolist() for k in by},
                   by_scan={k: np.mean([z[:, 0, cut] @ (q / q.sum(1, keepdims=True)).T for q in masks.values()], axis=0).tolist() for k, z in scores.items()},
                   gaps={f"{p} - {q}": gap(p, q) for p, q in (
                       *((f"local_{t}", f"plain_{t}") for t in steps), (f"last_{L}", f"last_{P}"), (f"last_{L}", L), (f"last_{P}", P),
                       (P, "start"), (L, "start"), ("answers", P), ("answers", L), ("answers512", P), ("plain + answers512", "plain + plain_other"),
                       ("plain + local", "plain + plain_other"), ("plain + answers512", P), ("plain + plain_other", P), ("plain + local", P),
                       *((f"stack of plain and {q}", "stack of plain and plain_other") for q in ("answers", "answers512", L)),
                       ("stack of plain and plain_other", P))})
        final = by[L][0] - by[P][0]
        res["when"] = {t: ((by[f"local_{t}"][0] - by[f"plain_{t}"][0]) / final).tolist() for t in steps}
        res["where"] = ((by[f"last_{L}"][0] - by[f"last_{P}"][0]) / final).tolist()
        out[key] = res
    with (a.out / "by_measure.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "code", "features", "scan", "r2"])
        for k, z in scores.items():
            for v, view in enumerate(s.VIEWS):
                w.writerows(("whole" if j < m else "own", names[j % m], k, view, round(float(r), 6)) for j, r in enumerate(z[v, 0]))
    (a.out / "read.json").write_text(json.dumps(out, allow_nan=False, indent=1))
    print(json.dumps({k: out[k] for k in ("ref_gap", "passed", "people", "held")}), f"[{time.time() - t0:.0f} s] DONE", flush=True)


if __name__ == "__main__":
    main()
