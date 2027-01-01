"""Paired treatment effect estimates for the two whole-brain panels."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import score389 as score

PREVIOUS = score.CAUSAL / "stage306/pc"
sys.path.insert(0, str(PREVIOUS / "width"))
import width304b  # noqa: E402

ARMS = ("single", "join", "compress")
TASKS = range(100, 300)


def estimate(job):
    block, z, adj, own, tasks = job
    return width304b.errors(z, adj, own, block, tasks, [np.arange(len(z))])


def estimates(panel, workers, resume):
    data, (_, z, own, adj) = score.load(panel)
    errors = {}
    for method, (test, train, _) in data.items():
        spread = np.sqrt(np.mean(train.var(2), axis=(1, 2)))
        for arm in ARMS:
            scaled = test / spread[:, None, None, None] if arm == "join" else test
            blocks = [np.column_stack(score.build(scaled, train, arm, i)) for i in range(10)]
            # Split each run into small, independent batches so a slow worker
            # cannot hold up all 200 studies. map preserves run and study order.
            chunks = [TASKS[i : i + 10] for i in range(0, len(TASKS), 10)]
            jobs = [(b, z.astype(float), adj, own.astype(float), tasks) for b in blocks for tasks in chunks]
            part = score.HERE / f"partial_{panel}_{method}_{arm}.npz"
            if resume and part.is_file():
                with np.load(part) as f:
                    np.testing.assert_array_equal(f["inputs"], blocks)
                    np.testing.assert_array_equal(f["tasks"], TASKS)
                    values = f["errors"]
            else:
                results = []
                for j, row in enumerate(workers.map(estimate, jobs), start=1):
                    results.extend(row)
                    if j % 50 == 0:
                        print(panel, method, arm, len(results), "of", len(blocks) * len(TASKS), flush=True)
                values = np.asarray(results).reshape(len(blocks), len(TASKS))
            if values.shape != (10, len(TASKS)) or not np.isfinite(values).all():
                raise ValueError((panel, method, arm))
            if (panel, method, arm) == ("main10", "contrastive", "single"):
                saved = json.loads((PREVIOUS / "run/measure_ref.json").read_text())["average both"]
                orig = np.array([saved[f"contrastive 10|{s}"] for s in range(66, 76)])
                delta = np.max(np.abs(values - orig))
                print(f"Maximum difference from stage 306 over 2,000 estimates {delta:.3g}", flush=True)
                if delta > 1e-4:
                    raise ValueError("old bias estimates do not repeat")
            tmp = part.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, errors=values, inputs=blocks, tasks=TASKS)
            tmp.replace(part)
            errors[f"{method}_{arm}"] = values
            print(panel, method, arm, "done", flush=True)
    np.savez_compressed(score.HERE / f"bias_{panel}.npz", **errors)


def describe(panel):
    rng = np.random.default_rng(389)
    draws = rng.integers(len(TASKS), size=(10000, len(TASKS)))

    def interval(x):
        lo, hi = np.percentile(x[draws].mean(1), [2.5, 97.5])
        return f"{x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"

    with np.load(score.HERE / f"bias_{panel}.npz") as d:
        base_c, base_a = [d[f"{m}_single"].mean(0) for m in score.METHODS]
        for arm in ARMS:
            c, a = [d[f"{m}_{arm}"].mean(0) for m in score.METHODS]
            print(panel, arm, f"C {c.mean():.4f}, AE {a.mean():.4f}, lead", interval(a - c))
            if arm != "single":
                print(
                    "   fall in C bias",
                    interval(base_c - c),
                    "AE",
                    interval(base_a - a),
                    "change in lead",
                    interval((a - c) - (base_a - base_c)),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--panels", nargs="+", choices=("main8", "main10"), default=("main8", "main10"))
    parser.add_argument("--resume", action="store_true", help="reuse completed arms of this same run")
    args = parser.parse_args()
    if not args.report:
        with ProcessPoolExecutor(args.jobs) as workers:
            for panel in args.panels:
                estimates(panel, workers, args.resume)
    for panel in args.panels:
        describe(panel)
