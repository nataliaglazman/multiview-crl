"""Independent recount from the three paired sets of group results. No trainer imports."""
import json
import sys
from pathlib import Path

import numpy as np


def decide(auto, local):
    return (sum(auto["each network"]) / 3 >= .015 and min(auto["each network"]) > 0
            and auto["interval"][0] > 0 and sum(local["each network"]) > 0)


def compare(x, y):
    d = x - y
    gen = np.random.default_rng(0)
    seeds = gen.choice(3, (1000, 3))
    values = [np.mean(row[ix]) for row, ix in zip(d[:, 1:].T, seeds)]
    return {"first": float(np.mean(x[:, 0])), "second": float(np.mean(y[:, 0])),
            "lead": float(np.mean(d[:, 0])), "each network": d[:, 0].tolist(),
            "interval": np.quantile(values, [.025, .975]).tolist()}


def check(folder):
    result = json.loads((folder / "result.json").read_text())
    if not 0 <= result["reference_error"] < .0001:
        raise ValueError("bad reference agreement")
    rows = {}
    with np.load(folder / "groups.npz", allow_pickle=False) as groups:
        if len(groups.files) != 3 * (3 * 2 * 6 + 2):
            raise ValueError("missing control results")
        for key in groups.files:
            arm, scan, outcome, family = key.split("|")
            if arm == "o":
                continue
            title = {"j": "auto", "k": "local"}[arm] + key[1:]
            x, y = groups["o" + key[1:]], groups[key]
            if not all(a.shape == (3, 1001) and np.isfinite(a).all() for a in (x, y)):
                raise ValueError("incomplete group results")
            got = compare(y, x) if outcome in ("usual", "bias") else compare(x, y)
            for k, value in got.items():
                if not np.allclose(value, result["comparisons"][title][k], rtol=0., atol=1e-12):
                    raise ValueError(f"recount disagrees on {title}, {k}")
            rows[title] = got
    if set(rows) != set(result["comparisons"]):
        raise ValueError("outcomes differ")
    pair = [rows[f"{k}|side|own|all"] for k in ("auto", "local")]
    proceed = decide(*pair)
    if bool(proceed) != result["edge_1mm"]:
        raise ValueError("wrong decision")
    print("RECOUNT PASSES", len(rows))
    for name, row in zip(("auto", "local"), pair):
        print(name, row["first"], row["second"], row["lead"], row["interval"], row["each network"])
    print("EDGE_AT_1MM" if proceed else "NO_EDGE_ESTABLISHED_AT_1MM")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
