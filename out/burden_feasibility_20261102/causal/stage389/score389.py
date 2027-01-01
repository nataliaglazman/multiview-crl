"""Local synthetic test of equally pooled encoders. Run from stage389 with one BLAS thread."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import pool389 as pool

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(CAUSAL / "stage278"))
import tally  # noqa: E402

BASE = json.loads((CAUSAL / "stage123/a.json").read_text())
PANELS = ("main8", "main10", "cube")
METHODS = ("contrastive", "autoencoder")
VIEWS = ("T1", "FLAIR", "both")


def source(panel, method, seed):
    if panel == "cube":
        stage = 302 if method == "contrastive" else 352
        (path,) = (CAUSAL / f"stage{stage}/bundles").glob(f"*cube_nb1999*_s{seed}.npz")
        return path, None
    prefix = ("c8" if panel == "main8" else "p10") if method == "contrastive" else "ae" + panel[4:]
    row = BASE[f"{prefix}_s{seed}"]
    return ROOT / row["path"], row


def load(panel):
    group, ref = {}, None
    width = 10 if panel == "main10" else 8
    start = 66 if width == 10 else 6
    for method in METHODS:
        test, train, old = [], [], []
        for seed in range(start, start + 10):
            path, archived = source(panel, method, seed)
            with np.load(path) as d:
                meta = json.loads(str(d["meta"]))
                if (
                    meta["step"] != 20000
                    or meta["untrained"]
                    or meta["features"] != "code"
                    or Path(meta["source_run"]).name != path.stem
                    or not path.stem.endswith(f"_s{seed}")
                ):
                    raise ValueError(path)
                names = meta["content_factor_names"]
                arrays = [d[k] for k in ("z_content", "z_own", "causal_adj")]
                if ref is None:
                    ref = (names, *arrays)
                if names != ref[0] or not all(np.array_equal(a, b) for a, b in zip(arrays, ref[1:])):
                    raise ValueError(f"row or factor mismatch in {path}")
                code = np.stack([d["emb_view1"], d["emb_view2"]])
                if code.shape != (2, 1000, width) or not np.isfinite(code).all():
                    raise ValueError(path)
                test.append(code)
                old.append(archived)
            if panel != "cube":
                with np.load(CAUSAL / "pool" / path.name) as d:
                    info = json.loads(str(d["meta"]))
                    if (
                        info["step"] != 20000
                        or info["run"] != path.stem
                        or Path(info["bank"]).name != "bank_causal_nofield_fixedpos"
                        or info["t1key"] != "t1_04"
                        or not info["residual"]
                        or info.get("gauge", "stored") != "stored"
                        or d["code_train"].shape != (2, 2000, width)
                        or not np.allclose(code, d["code_test"], atol=1e-6)
                        or not np.array_equal(ref[1], d["zc_test"][:, [0, 1, 2, 5, 6, 7, 8]])
                    ):
                        raise ValueError(f"training export mismatch for {path}")
                    train.append(d["code_train"])
        group[method] = np.array(test, float), np.array(train, float), old
    return group, ref


def build(test, train, arm, i):
    if arm == "single":
        return test[i]
    idx = pool.trio(i)
    if arm == "join":
        return pool.join(test[idx])
    if arm != "compress":
        raise ValueError(arm)
    models = pool.fit(train[idx])
    return np.stack([pool.project(m, test[idx, v]) for v, m in enumerate(models)])


def evaluate(arg):
    x, own = arg
    result = tally.read_view(x, own)
    return {k: result[k] for k in ("r2", "last", "pair")}


def held(row):
    return all(min(row[v]["last"], row[v]["pair"]) >= 0.4 for v in VIEWS[:2])


def spot(row):
    return all(row[v]["r2"][3] >= 0.4 for v in VIEWS[:2])


def check(panel, data, scores):
    for m, expected in zip(METHODS, {"main8": (6, 0), "main10": (10, 0), "cube": (7, 0)}[panel]):
        rows = scores[m]["single"]
        actual = sum(map(spot if panel == "cube" else held, rows))
        if actual != expected:
            raise ValueError((panel, m, actual, expected))
        if panel != "cube":
            for a, r in zip(data[m][2], rows):
                for v in VIEWS[:2]:
                    np.testing.assert_allclose([r[v]["last"], r[v]["pair"]], a[v]["kernel"], atol=1e-6, rtol=0)


def measure(panel, workers):
    data, (names, _, own, _) = load(panel)
    scores = {m: {} for m in METHODS}
    arms = ("single", "join") if panel == "cube" else ("single", "join", "compress")
    for arm in arms:
        jobs = []
        for m, (test, train, _) in data.items():
            for i in range(10):
                a, b = build(test, train, arm, i)
                jobs.extend((x, own) for x in (a, b, np.column_stack([a, b])))
        values = iter(workers.map(evaluate, jobs))
        for m in METHODS:
            scores[m][arm] = [{v: next(values) for v in VIEWS} for i in range(10)]
        if arm == "single":
            check(panel, data, scores)
        print(panel, arm, "done", flush=True)
    result = {"names": names, "scores": scores}
    (HERE / f"{panel}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as workers:
        for name in args.panels:
            measure(name, workers)
