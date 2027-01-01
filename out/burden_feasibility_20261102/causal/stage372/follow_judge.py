"""Test the higher-volume prediction only on the extra 15 runs specified in NOTES.md."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations

import numpy as np

from judge import D, S, digest, exact, wins, VIEWS
from follow import runs, ARMS, SEEDS

OUT = S / "more"


def scores_first():
    checks = json.loads((OUT / "replay.json").read_text())
    seen = {row["checkpoint"] for row in json.loads((S / "manifest.json").read_text()).values()}
    assert len(seen) == 35
    rows = {}
    for name, folder in runs():
        check = checks[name]
        path = OUT / "blind" / f"{name}.npz"
        with np.load(path) as a:
            assert a["model"] == check["checkpoint"] == digest(folder / "model.pt")
            assert check["checkpoint"] not in seen
            seen.add(check["checkpoint"])
            assert check["scores"] == digest(path)
            assert a["program"] == digest(S / "volume.py")
            assert a["ratios"].min() > 0 and a["residual_error"].max() < .05
            assert a["metrics"].shape == (2, 1000, 4) and np.isfinite(a["metrics"]).all()
            assert a["batch"] == 16
            v = a["metrics"][:, :, 0].mean(1)
        assert check["source"] == folder.name + ".npz"
        if check["score_vs_archive"] > .001:
            for k in ("tf32_vs_archive", "fp32_vs_score", "fp32_b16_vs_score"):
                assert 0 <= check[k] <= .001
        rows[name] = [*map(float, v), float(v.mean())]
    assert len(seen) == 50
    with (OUT / "scores_before_join.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", *VIEWS, "volume"])
        for name, row in rows.items():
            w.writerow([name, *row])
    return rows, checks


def outcome(entry):
    # Evaluate on the archive. Also check that any precision exception keeps its label.
    sys.path.insert(0, str(D / "causal/stage96"))
    import nonlinear_complete as criterion
    from threadpoolctl import threadpool_limits
    name, check = entry
    with np.load(D / "causal" / check["source"]) as b, np.load(OUT / "blind" / f"{name}.npz") as a:
        own = b["z_own"].astype(float)
        ref = np.stack([b["emb_view1"], b["emb_view2"]]).astype(float)
        raw = a["raw"].astype(float)
    diff = (np.sqrt(((raw - ref) ** 2).mean(1)) / ref.std(1)).max()
    assert abs(diff - check["score_vs_archive"]) < 1e-10
    assert own.shape == (1000, 7) and ref.shape == raw.shape == (2, 1000, 8)

    def evaluate(x):
        with threadpool_limits(limits=1):
            scores = [criterion.readouts(view, own)["kernel"] for view in x]
        assert np.isfinite(scores).all()
        return scores

    kernel = evaluate(ref)
    weakest = min(map(min, kernel))
    result = dict(kernel=kernel, weakest=weakest, complete=weakest >= .40)
    if diff > .001:
        result["rechecked"] = evaluate(raw)
        assert (min(map(min, result["rechecked"])) >= .40) == result["complete"]
    print(name, "readout done", flush=True)
    return result


def judge():
    rows, checks = scores_first()
    print("Score table frozen", digest(OUT / "scores_before_join.csv"), flush=True)
    names = [f"{arm}_{seed}" for arm in ARMS for seed in SEEDS]
    assert names == list(rows) == list(checks)
    with ProcessPoolExecutor(max_workers=4) as pool:
        tests = dict(zip(names, pool.map(outcome, checks.items())))
    (OUT / "readouts.json").write_text(json.dumps(tests, indent=2, allow_nan=False) + "\n")
    with (OUT / "by_run.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method", "seed", "complete", "weakest_r2", "volume_t1", "volume_flair", "volume"])
        for name, row in rows.items():
            w.writerow([*name.split("_"), int(tests[name]["complete"]), tests[name]["weakest"], *row])
    y = np.array([tests[n]["complete"] for n in names], bool)
    x = -np.array([rows[n][-1] for n in names])  # judge.exact treats lower as best
    g = np.repeat(list(ARMS), len(SEEDS))
    details = {}
    for arm in ARMS:
        same = g == arm
        details[arm] = dict(complete=int(y[same].sum()), result=exact(x[same], y[same], g[same]))
    total = exact(x, y, g)
    verdict = "no mixed groups"
    if total:
        # Preserve correlations between different training methods for a given seed.
        grid = y.reshape(len(ARMS), len(SEEDS))
        dist = []
        for order in permutations(range(len(SEEDS))):
            dist.append(sum(float(wins(x[g == arm], row)) for arm, row in zip(ARMS, grid[:, order])))
        assert total["wins"] == dist[0] and len(dist) == 120
        total["same_seed_p"] = float(np.mean(np.array(dist) >= total["wins"]))
        mixed = [d["result"]["auc"] for d in details.values() if d["result"]]
        supported = (len(mixed) >= 2 and min(mixed) > .5 and total["auc"] >= .75
                     and max(total["p"], total["same_seed_p"]) <= .05)
        verdict = "supported" if supported else "weak" if total["auc"] <= .60 else "uncertain"
    result = dict(by_arm=details, total=total, verdict=verdict)
    text = json.dumps(result, indent=2, allow_nan=False)
    (OUT / "result.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    judge()
