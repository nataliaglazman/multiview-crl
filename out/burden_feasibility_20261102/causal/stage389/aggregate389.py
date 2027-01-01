"""Read extract389.py's stream of aggregate scores. Keep only the printed summary."""

import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = tuple(f"{k}_{h}" for k in ("R1", "P1t", "P1") for h in ("both", "average"))
RUNS = np.vstack([np.arange(3), np.random.default_rng(344).integers(3, size=(1000, 3))])


def unpack(data):
    arrays = []
    names = data["R1_both_names"].tolist()
    for key in ARMS:

        def get(x):
            return data[f"{key}_{x}"]

        if (
            key != f"{get('kind')}_{get('how')}"
            or int(get("held")) != 272
            or int(get("n")) != 982
            or get("names").tolist() != names
        ):
            raise ValueError("wrong file or people/measure counts")
        point, boot = get("r2"), get("boot")
        if point.shape != (3, 253) or boot.shape != (3, 1000, 253):
            raise ValueError("unexpected score shape")
        arrays.append(np.concatenate([point[:, None], boot], 1))
    scores = np.array(arrays, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("missing statistics")
    return scores, names


def weights(names):
    meta = json.loads((HERE.parent / "stage371/measures371.json").read_text())["measures"]
    family = {m["name"]: m["family"] for m in meta}
    if len(set(names)) != 253 or set(names) != set(family):
        raise ValueError("not the 253 measures from stage 371")
    groups = {}
    for label in sorted(set(family.values())):
        mask = np.array([family[n] == label for n in names])
        groups[label] = mask / mask.sum()
    if len(groups) != 4:
        raise ValueError("wrong families")
    return {"equal families": np.mean(list(groups.values()), 0), **groups}


def middle(x):
    """Resample training runs in lockstep, with the original estimate in position 0."""
    return np.median(x[:, RUNS, np.arange(len(RUNS))[:, None]], axis=2)


def interval(x):
    low, high = np.percentile(x[1:], [2.5, 97.5])
    return f"{x[0]:+.5f} [{low:+.5f}, {high:+.5f}]"


def show(label, scores):
    c, avg, a, a_avg, own, own_avg = scores
    best = np.max(scores[2:], axis=0)
    print(label)
    print("  " + ", ".join(f"{k} {v[0]:.5f}" for k, v in zip(ARMS, scores)))
    for name, v in (
        ("side gap", c - a),
        ("average C vs side AE", avg - a),
        ("change for C / change in gap with AE fixed", avg - c),
        ("change for AE at equal steps", a_avg - a),
        ("change for AE at own step", own_avg - own),
        ("average C vs better of two AE at equal steps", avg - np.maximum(a, a_avg)),
        ("average C vs best of all four AE", avg - best),
    ):
        print("  ", name, interval(v))


def report(scores, names):
    groups = weights(names)
    per_measure = middle(scores)
    plain = per_measure.mean(-1)
    np.testing.assert_allclose(plain[:4, 0], [0.2499, 0.2678, 0.2391, 0.2317], rtol=0, atol=0.0001)
    print("272 people, three runs, paired 95% intervals from 1,000 draws of people and runs")
    show("equal measures, middle per measure", plain)
    old = original()
    mask = np.array([n in old for n in names])
    for label, keep in (("original 84", mask), ("remaining 169", ~mask)):
        show(label + ", middle per measure", per_measure[..., keep].mean(-1))
    for name, w in groups.items():
        runs = scores @ w
        show(name + ", middle after weighting", middle(runs))
        if name == "equal families":
            ref = json.loads((HERE.parent / "stage371/out/result.json").read_text())["codes"][
                "R1; both scans; reading; 253, families alike"
            ]
            np.testing.assert_allclose(runs[0, :, 0], ref["runs"], atol=1e-9, rtol=0)
            check = middle(runs)[0]
            np.testing.assert_allclose(
                [check[0], *np.percentile(check[1:], [2.5, 97.5])], ref["value"], atol=1e-6, rtol=0
            )
            print("  C change for seeds 42, 1, 2", (runs[1, :, 0] - runs[0, :, 0]).round(5).tolist())


def original():
    meta = json.loads((HERE.parent / "stage371/measures371.json").read_text())["measures"]
    return {m["name"] for m in meta if m["old"]}


def bias_report(data):
    ref = json.loads((HERE.parent / "stage328/out/result.json").read_text())["codes"]
    results = []
    for arm in ("R1_side", "R1_average", "P1t_side"):
        pieces, names = [], []
        for chunk in range(6):
            key = f"{arm}_{chunk}_"
            labels = [f"{arm.split('_')[0]}_s{s}" for s in (42, 1, 2)]
            if int(data[key + "held"]) != 272 or data[key + "labels"].tolist() != labels:
                raise ValueError("wrong count or run labels")
            j = data[key + "ways"].tolist().index("a tenth")
            names.extend(data[key + "names"].tolist())
            pieces.append(data[key + "bias"][:, j])
        block = np.concatenate(pieces, axis=-1)
        if block.shape != (3, 1001, 84) or set(names) != original():
            raise ValueError("wrong measures")
        run = block.mean(-1)
        fixed = np.median(run, 0)
        np.testing.assert_allclose(
            [fixed[0], *np.percentile(fixed[1:], [2.5, 97.5])],
            ref[arm.replace("_", "; ")]["bias"]["a tenth"],
            atol=1e-9,
            rtol=0,
        )
        results.append(run)
    print("84 measures, 100 simulated studies per measure, paired 95% intervals")
    for name, values in (
        ("people only", np.median(results, axis=1)),
        ("people and runs", middle(np.array(results))),
    ):
        side, avg, ae = values
        print(name)
        print("  C side, C average, AE side", values[:, 0].round(5).tolist())
        print("  Initial bias lead", interval(ae - side))
        print("  Final bias lead", interval(ae - avg))
        print("  Fall in contrastive bias / change in lead", interval(side - avg))


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as d:
        if "--bias" in sys.argv:
            bias_report(d)
        else:
            report(*unpack(d))
