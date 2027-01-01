"""After the primary analysis, check for recovery when no run passed on its own."""

from concurrent.futures import ProcessPoolExecutor
import itertools
import json

import numpy as np

import score389 as s


def diagnostics(workers):
    scores = json.loads((s.HERE / "main8.json").read_text())["scores"]
    failed = [i for i, r in enumerate(scores["contrastive"]["single"]) if not s.held(r)]
    groups = list(itertools.combinations(failed, 3))
    if len(failed) != 4:
        raise ValueError("single runs changed")
    data, (_, _, own, _) = s.load("main8")
    for method in s.METHODS:
        single, joined = [scores[method][key] for key in ("single", "join")]
        passed = np.array([s.held(r) for r in single])
        print(
            method,
            "original trios with at least one complete member",
            sum(passed[s.pool.trio(i)].any() for i in range(10)),
        )
        mean = np.array([np.mean(r["both"]["r2"]) for r in single])
        delta = [np.mean(r["both"]["r2"]) - mean[s.pool.trio(i)].max() for i, r in enumerate(joined)]
        print("  Join minus best member, two scans", np.round(delta, 4).tolist())
        print("  Positive", int(np.sum(np.array(delta) > 0)), "mean", round(float(np.mean(delta)), 4))
        blocks = []
        for group in groups:
            a, b = s.pool.join(data[method][0][list(group)])
            blocks.extend((a, b, np.column_stack([a, b])))
        results = iter(workers.map(s.evaluate, [(b, own) for b in blocks]))
        for group in groups:
            r = {v: next(results) for v in s.VIEWS}
            print(
                "  Seeds",
                *(i + 6 for i in group),
                "complete",
                s.held(r),
                "worst T1 / FLAIR",
                *(round(min(r[v]["last"], r[v]["pair"]), 4) for v in s.VIEWS[:2]),
                "mean both",
                round(float(np.mean(r["both"]["r2"])), 4)
            )


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as workers:
        diagnostics(workers)
