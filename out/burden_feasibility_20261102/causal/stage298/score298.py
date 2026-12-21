"""Stage 298. From the repo root, PYTHONPATH=. python .../score298.py --workers 6."""

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from eval.causal.effect_estimation import estimate_ate, unadjusted_ate
from eval.causal.tabular_scm import simulate_tabular
from eval.metrics.bundle_identity import factor_digest, require_same_rows

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
ROOT = D.parents[1]
S283 = HERE.parent / "stage283"
sys.path.insert(0, str(S283))
import score283

NAMES = ["brain", "ventricle", "burden", "spot", "thickness", "temporal", "lr", "sulcal"]
COLS = [0, 1, 2, 3, 5, 6, 7, 8]
VIEWS = ("T1", "FLAIR")
CONDITIONS = ("on", "off")
CONTROLS = ("none", "tabular", "seven", "eight")
SEEDS = range(6, 16)
TASKS = range(100)
J = NAMES.index("spot")
MARGIN = 0.02


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_inputs():
    scores = json.loads((S283 / "scores.json").read_text())["rows"]
    codes, records = {}, {}
    ref = None
    for bank in ("h", "l"):
        path = D / f"bank_causal_nofield_fixedpos_s283{bank}"
        expected = np.load(path / "test_zc.npy")[:, COLS]
        graph = np.load(path / "causal_adj.npy")[np.ix_(COLS, COLS)]
        require(not (graph[J].any() or graph[:, J].any()), "spot is not isolated")
        generators = set()
        for width in (9, 11):
            for seed in SEEDS:
                name = score283.run_name(bank, width, seed)
                run = D / "runs" / name
                file = D / "causal" / f"{name}.npz"
                saved = scores[f"{bank}_c{width}_s{seed}"]
                args = json.loads((run / "report.json").read_text())["args"]
                require((ROOT / saved["path"]).resolve() == file and saved["names"] == NAMES, name)
                require((ROOT / args["bank"]).resolve() == path and args["t1key"] == "t1_04", name)
                require(int(args["seed"]) == seed and int(args["content_units"]) == width, name)
                with np.load(file, allow_pickle=False) as bundle:
                    m = json.loads(str(bundle["meta"]))
                    require(Path(m["source_run"]).name == name and m["step"] == 20000, name)
                    require(m["features"] == "code" and not m["untrained"] and m["causal"], name)
                    require(m["n_rows"] == 1000 and m["evaluation_distribution"] == "match", name)
                    require(m["content_factor_names"] == NAMES and m["views"] == ["1", "2"], name)
                    require(m["factor_digest"] == factor_digest(bundle), name)
                    generators.add(m["generator_digest"])
                    records[name] = m
                    z, u = bundle["z_content"], bundle["z_own"]
                    require(z.shape == u.shape == (1000, 8) and np.isfinite([z, u]).all(), name)
                    np.testing.assert_array_equal(z, expected)
                    np.testing.assert_array_equal(bundle["causal_adj"], graph)
                    if ref is None:
                        ref = z, u, graph
                    for arr, target in zip((z, u, graph), ref):
                        np.testing.assert_array_equal(arr, target)
                    for i, view in enumerate(VIEWS, 1):
                        x = bundle[f"emb_view{i}"].astype(float)
                        require(x.shape == (1000, width) and np.isfinite(x).all(), name)
                        codes[bank, width, seed, view] = x
        require(len(generators) == 1, f"mixed generators within {bank}")
    require_same_rows(records)
    require(len(records) == len(scores) == 40 and len(codes) == 80, "incomplete design")
    return ref[0].astype(float), codes


def paired_task(z, seed, folds):
    ref = simulate_tabular(z, seed=seed)
    w = ref.covariates
    streams = np.random.SeedSequence(seed).spawn(5)
    signs = np.random.default_rng(streams[0]).choice((-1.0, 1.0), size=8)
    rng = np.random.default_rng(streams[2])
    uniform, noise = rng.random(len(z)), rng.standard_normal(len(z))
    terms = (z - z.mean(axis=0)) / z.std(axis=0) * signs
    q = terms.sum(axis=1)
    scale = q.std()
    on = (q - q.mean()) / scale
    off = on - terms[:, J] / scale
    seven = np.delete(terms, J, axis=1).sum(axis=1)
    np.testing.assert_allclose(off, (seven - seven.mean()) / scale, atol=1e-10, rtol=0)
    result = {}
    for key, image in zip(CONDITIONS, (on, off)):
        index = image + (w[:, 0] + w[:, 1]) / np.sqrt(3.2)
        p = 0.1 + 0.8 / (1 + np.exp(-np.clip(index, -700, 700)))
        a = (uniform < p).astype(int)
        y0 = index + 0.5 * w[:, 2] + noise
        y1 = y0 + 1.0
        np.testing.assert_allclose(y1 - y0, 1.0, atol=1e-10, rtol=0)
        if key == "on":
            np.testing.assert_array_equal(a, ref.treatment)
            np.testing.assert_allclose([p, y0, y1], [ref.propensity, ref.y0, ref.y1], atol=1e-10, rtol=0)
        require(all(np.unique(a[train]).size == 2 for train, _ in folds), (seed, key))
        result[key] = w, a, y0 + a
    return result


def weights():
    rng = np.random.default_rng(298)
    pairs = [(rng.integers(10, size=10), rng.integers(100, size=100)) for _ in range(10000)]
    return tuple(np.array([np.bincount(p[i], minlength=n) for p in pairs]) / n for i, n in enumerate((10, 100)))


def interval(x, boot):
    runs, tasks = boot
    if x.shape == (100,):
        draws = tasks @ x
    else:
        require(x.shape == (10, 100), x.shape)
        draws = ((runs @ x) * tasks).sum(axis=1)
    return np.array([x.mean(), *np.percentile(draws, [2.5, 97.5])])


def inside(ci):
    return ci[1] > -MARGIN and ci[2] < MARGIN


def sensitivity(errors, boot):
    passed = True
    lines = ["Controls             mean ATE     bias      MAE    clipped"]
    for key in CONDITIONS:
        for arm in CONTROLS:
            x, clip = errors[key, arm].T
            lines.append(
                f"{key:4} {arm:10} {1+x.mean():13.5f} {x.mean():8.5f} " f"{abs(x).mean():8.5f} {clip.mean():9.5f}"
                if arm != "none"
                else f"{key:4} {arm:10} {1+x.mean():13.5f} {x.mean():8.5f} {abs(x).mean():8.5f}        NA"
            )
        oracle = errors[key, "eight"][:, 0]
        ci = interval(errors[key, "seven"][:, 0] - oracle, boot)
        lines.append(f"O_{key} {ci[0]:+.6f} [{ci[1]:+.6f}, {ci[2]:+.6f}]")
        passed &= abs(oracle.mean()) <= 0.03
        passed &= (ci[0] >= MARGIN and ci[1] > 0) if key == "on" else inside(ci)
    lines.append("Sensitivity passes" if passed else "Sensitivity fails. Benchmark inconclusive.")
    return passed, "\n".join(lines) + "\n"


def fit(a, y, x, folds, n_tab):
    if x is None:
        result = unadjusted_ate(a, y)
    else:
        result = estimate_ate(a, y, x, folds, learner="rbf", clip=0.025, seed=0, tabular_width=n_tab)
    require(np.isfinite(list(result.values())).all(), "nonfinite estimate")
    return result["ate"] - 1.0, result.get("clipped_fraction", 0.0)


# The PC's forked workers share read-only inputs and one set of folds.
def score_task(seed):
    rows = []
    for key, (w, a, y) in studies[seed].items():
        if mode == "controls":
            for arm, x in zip(CONTROLS, (None, w, np.c_[w, np.delete(z, J, axis=1)], np.c_[w, z])):
                rows.append((key, arm, seed, *fit(a, y, x, folds, 0 if x is None else x.shape[1])))
        else:
            for given, base in enumerate((w, np.c_[w, z[:, J]])):
                for label, code in codes.items():
                    rows.append((key, given, *label, seed, *fit(a, y, np.c_[base, code], folds, base.shape[1])))
    return rows


def run_phase(phase, workers, out):
    global mode
    mode = phase
    start = time.monotonic()
    path = out / f"{phase}.csv"
    with mp.get_context("fork").Pool(workers) as pool, path.open("x", newline="") as f:
        writer = csv.writer(f)
        labels = ["arm"] if phase == "controls" else ["given", "bank", "width", "seed", "view"]
        writer.writerow(["condition", *labels, "task", "error", "clipped"])
        values = {}
        for count, rows in enumerate(pool.imap(score_task, TASKS), 1):
            require(len(rows) == (8 if phase == "controls" else 320), "missing fit")
            writer.writerows(rows)
            f.flush()
            for *label, task, err, clip in rows:
                require(task == count - 1, "out-of-order task")
                values.setdefault(tuple(label), []).append((err, clip))
            if count % 5 == 0:
                print(phase, count, "/ 100 tasks", round(time.monotonic() - start, 1), "s", flush=True)
    require(len(values) == len(rows) and all(len(v) == 100 for v in values.values()), "missing cells")
    return {k: np.asarray(v) for k, v in values.items()}


@threadpool_limits.wrap(limits=1)
def main():
    global z, codes, folds, studies
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    warnings.simplefilter("error", ConvergenceWarning)
    z, codes = load_inputs()
    print("Inputs pass", len(codes), "view codes", flush=True)
    folds = tuple(KFold(5, shuffle=True, random_state=0).split(z))
    studies = [paired_task(z, seed, folds) for seed in TASKS]
    print("Tasks pass", len(studies), "pairs", flush=True)
    if args.check:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    controls = run_phase("controls", args.workers, args.out)
    passed, report = sensitivity(controls, weights())
    (args.out / "controls.txt").write_text(report)
    print(report, flush=True)
    if passed:
        run_phase("codes", args.workers, args.out)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
