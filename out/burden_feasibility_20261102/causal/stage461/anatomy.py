"""Recompute paired intervals within each saved report, with its original resampling."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 1, 2)
ORDER = ("T1", "FLAIR", "side")
ARMS = {
    (1, False): "canb",
    (1, True): "xpyz",
    (2, False): "sqmba",
    (2, True): "cenbo",
}
EXPECTED = {
    (1, "whole"): (.0106, .0031, .0182),
    (2, "whole"): (.0095, -.0016, .0210),
    (1, "all"): (.0061, .0007, .0110),
    (2, "all"): (.0021, -.0040, .0091),
    (1, "faint"): (.0080, .0009, .0146),
    (2, "faint"): (.0036, -.0049, .0119),
}


def save(file, rows):
    with (ROOT / file).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def describe(x, own):
    assert x.shape == (3, 1001) and np.isfinite(x).all()
    idx = np.random.default_rng(0 if own else [406, 3]).integers(0, 3, (1000, 3))
    y = x[idx, np.arange(1, 1001)[:, None]].mean(1)
    return [x[:, 0].mean(), *np.percentile(y, [2.5, 97.5]), *x[:, 0]]


def contrasts(res, what, group=0):
    own = what != "whole"
    folder = ("447/back/late" if res == 1 else "447/back/now") if own else (
        "427/back" if res == 1 else "420/back"
    )
    with np.load(ROOT.parent / f"stage{folder}/draws.npz") as z:
        if not own:
            np.testing.assert_array_equal(z["seeds"], SEEDS)
            assert z["groups"][0] == "253, families alike"
        group_name = what if own or group == 0 else z["groups"][group]
        arrays = {}
        for name, k in zip(("C", "A", "cross", "localAE", "within"), ARMS[res, own]):
            a, b, j = [
                z[f"{k}|{h}|{what}"] if own else z[f"{k}_{h}"][:, :, group]
                for h in ORDER
            ]
            m = (a + b) / 2
            if own:
                np.testing.assert_allclose(z[f"{k}|one|{what}"], m, atol=1e-9)
            arrays[name] = np.stack([a, b, m, j, j - m, j - a, j - b])
    d = dict(plain=arrays["C"] - arrays["A"], local=arrays["cross"] - arrays["localAE"],
             Cgain=arrays["cross"] - arrays["C"], Again=arrays["localAE"] - arrays["A"])
    d["change"] = d["local"] - d["plain"]
    np.testing.assert_allclose(d["change"], d["Cgain"] - d["Again"], atol=1e-12)
    if res == 2:
        d["withinLead"] = arrays["within"] - arrays["localAE"]
        d["withinOverCross"] = arrays["within"] - arrays["cross"]
    if not group:
        np.testing.assert_allclose(describe(d["local"][3], own)[:3], EXPECTED[res, what], atol=.0002)
    for name, block in {**arrays, **d}.items():
        np.testing.assert_allclose(block[3], block[2] + block[4], atol=1e-12)
        for k, x in zip(("T1", "FLAIR", "single", "both", "extra", "addFLAIR", "addT1"), block):
            yield dict(mm=res, measure=group_name, comparison=name, metric=k,
                       **dict(zip(("mean", "lo", "hi", "s42", "s1", "s2"), describe(x, own))))


def trajectories():
    ratios, matches = [], []
    for res, cross, ctl in ((1, 421, 427), (2, 415, 420)):
        for seed in SEEDS:
            def load(stage, name):
                path = ROOT.parent / f"stage{stage}/back/{name}s{seed}.json"
                return json.loads(path.read_text())

            share = load(ctl, "share_")
            assert share["passes"] and len(share["steps"]) == 10
            series = [row["ratio"] for row in share["steps"]]
            np.testing.assert_allclose(np.exp(np.log(series).mean()), share["share"])
            for row in share["steps"]:
                ratios.append(dict(mm=res, seed=seed, step=row["step"], ratio=row["ratio"],
                                   global_loss=row["usual match"], local_loss=row["small matches"]))
            arms = [("cross", cross, ""), ("localAE", ctl, "auto_" if res == 2 else "")]
            if res == 2:
                arms.append(("within", ctl, "own_"))
            for name, stage, prefix in arms:
                curve = load(stage, prefix)
                assert curve["seed"] == seed and curve["curve"][-1]["step"] == 20000
                for row in curve["curve"]:
                    train, valid = (row["small"][group] for group in ("training", "validation"))
                    matches.append(dict(mm=res, model=name, seed=seed, step=row["step"],
                                        train=train["right"], valid=valid["right"],
                                        train_loss=train["loss"], valid_loss=valid["loss"]))
    save("gradients.csv", ratios)
    save("matches.csv", matches)


if __name__ == "__main__":
    rows = []
    for res in (1, 2):
        for what in ("whole", "all", "faint"):
            rows.extend(contrasts(res, what))
        for group in range(2, 6):
            rows.extend(contrasts(res, "whole", group))
    save("anatomy.csv", rows)
    trajectories()
    print("Reproduced all six group differences and intervals.")
