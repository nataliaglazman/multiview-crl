"""Stage 104, post hoc and described only (no rule): does independence point at the own parts' subspace on the bank?

For each of stage 97's ten codes, kinds of 7-dimensional linear chart of the shared variates:
  - chosen: the exogenous chart, its restart refitted (checked against exogenous.json);
  - oracle: needs labels, the span of the regression of the own parts on the variates (first 500 test subjects), in
    its QR basis and, since the contrast depends on the basis within a span, rotated within its span to the lowest
    contrast (fitted on the fitting subjects, 5 restarts, the one with the lowest held-out contrast kept, as for the
    exogenous chart; also the best restart on the test subjects, which favours the oracle);
  - random: 20 random orthonormal subspaces in a random basis, and 5 of them rotated within their span the same way
    (2 restarts).
Each one's cross-cumulant contrast on the other 500 test subjects (both views), against a null with the same marginals
and exact independence (each coordinate's subjects permuted separately, the same permutation in both views); and each
one's linear last value and ventricle-burden worst on those 500 subjects, next to the full 10 variates', and each own
part's cross-validated linear R2 from the chosen and oracle charts (T1).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python out/burden_feasibility_20261102/causal/stage104/oracle_contrast.py OUT.json > OUT.txt
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "causal" / "stage96"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chart_check as C  # noqa: E402
import exogenous_chart as X  # noqa: E402
import nonlinear_complete as NC  # noqa: E402
import pool_check  # noqa: E402

DRAWS, ROTATED_RANDOM = 20, 5
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]


def contrast(y):
    """(2, n, m) -> the contrast over both views' rows."""
    return float(X.dependence(torch.as_tensor(np.concatenate(y), dtype=torch.float32)))


def linear(code, own):
    code, own = NC.O.standardized(code), NC.O.standardized(own)
    return [float(NC.O.explained(code, own)[0][-1]), float(NC.O.explained(code, own[:, NC.PAIR])[0][-1])]


def per_factor(code, own):
    pred = cross_val_predict(LinearRegression(), code, own, cv=5)
    return (1 - ((own - pred) ** 2).sum(0) / ((own - own.mean(0)) ** 2).sum(0)).round(3).tolist()


def fit_rotation(fit_rows, held_rows, seed):
    torch.manual_seed(seed)
    a = torch.nn.Parameter(0.5 * torch.randn(X.UNITS, X.UNITS))
    opt = torch.optim.Adam([a], lr=X.LR)
    for _ in range(X.STEPS):
        loss = X.dependence(fit_rows @ X.orthonormal(a, X.UNITS).T)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        r = X.orthonormal(a, X.UNITS)
        return r.numpy().astype(np.float64), float(X.dependence(held_rows @ r.T))


def rotated(w, fit_rows, held_rows, restarts):
    """Each restart's rotation of w within its span, as (rotated w, held contrast)."""
    wt = torch.as_tensor(w, dtype=torch.float32)
    return [(r @ w, held) for r, held in (fit_rotation(fit_rows @ wt.T, held_rows @ wt.T, s) for s in range(restarts))]


def main(out):
    torch.set_num_threads(3)
    done = json.loads((Path(__file__).resolve().parent / "exogenous.json").read_text())
    rng = np.random.default_rng(104)
    report = {}
    for s in X.SEEDS:
        run = f"{X.P}_s{s}"
        export = np.load(pool_check.POOL / f"{run}.npz")
        own = np.load(HERE / "causal" / f"{run}.npz")["z_own"].astype(np.float64)
        train, test = export["code_train"].astype(np.float64), export["code_test"].astype(np.float64)
        u_train, u_test, fit, held, _ = C.shared_variates(train, test, np.random.default_rng(0))
        fit_rows = torch.as_tensor(np.concatenate([u_train[0, fit], u_train[1, fit]]), dtype=torch.float32)
        held_rows = torch.as_tensor(np.concatenate([u_train[0, held], u_train[1, held]]), dtype=torch.float32)
        best = int(np.argmin(done[f"s{s}"]["dependence_held"]))
        w, dep = X.fit_w(fit_rows, held_rows, best)
        chosen = w.numpy().astype(np.float64)

        n = len(own)
        a, b = np.arange(n // 2), np.arange(n // 2, n)
        own_s = (own - own[a].mean(0)) / own[a].std(0)
        beta = np.linalg.lstsq(np.concatenate([u_test[0, a], u_test[1, a]]), np.concatenate([own_s[a], own_s[a]]),
                               rcond=None)[0]
        oracle = np.linalg.qr(beta)[0].T
        randoms = [np.linalg.qr(rng.standard_normal((u_test.shape[2], X.UNITS)))[0].T for _ in range(DRAWS)]

        def chart(w):
            return np.stack([u_test[v][b] @ w.T for v in range(2)])

        def null(w):
            y, vals = chart(w), []
            for _ in range(DRAWS):
                perm = np.stack([rng.permutation(len(b)) for _ in range(X.UNITS)], 1)
                vals.append(contrast(np.take_along_axis(y, np.repeat(perm[None], 2, axis=0), axis=1)))
            return vals

        oracle_rot = rotated(oracle, fit_rows, held_rows, 5)
        oracle_kept = min(oracle_rot, key=lambda x: x[1])[0]
        random_rot = []
        for r in randoms[:ROTATED_RANDOM]:
            random_rot.append(contrast(chart(min(rotated(r, fit_rows, held_rows, 2), key=lambda x: x[1])[0])))

        row = {
            "train_subjects": int(train.shape[1]),
            "refit_held_contrast": dep,
            "logged_held_contrast": done[f"s{s}"]["chosen_dependence"],
            "contrast": {"chosen": contrast(chart(chosen)), "oracle": contrast(chart(oracle)),
                         "random": [contrast(chart(r)) for r in randoms]},
            "rotated": {"oracle": contrast(chart(oracle_kept)),
                        "oracle_best_on_test": min(contrast(chart(w)) for w, _ in oracle_rot),
                        "random": random_rot},
            "null": {"chosen": null(chosen), "oracle": null(oracle)},
            "linear": {view: {"chosen": linear(chart(chosen)[v], own[b]), "oracle": linear(chart(oracle)[v], own[b]),
                              "all10": linear(u_test[v][b], own[b])} for v, view in enumerate(("T1", "FLAIR"))},
            "own_r2_T1": {"chosen": per_factor(chart(chosen)[0], own[b]),
                          "oracle": per_factor(chart(oracle)[0], own[b])},
        }
        report[f"s{s}"] = row
        c, rot, nl = row["contrast"], row["rotated"], row["null"]
        print(f"s{s}: contrast chosen {c['chosen']:.2f} (null {np.median(nl['chosen']):.2f}) | oracle QR basis "
              f"{c['oracle']:.2f}, rotated {rot['oracle']:.2f} (best on test {rot['oracle_best_on_test']:.2f}; null "
              f"{np.median(nl['oracle']):.2f}, 95th {np.percentile(nl['oracle'], 95):.2f}) | random median "
              f"{np.median(c['random']):.2f}, rotated {' '.join(f'{x:.2f}' for x in rot['random'])} | linear last T1 "
              f"chosen {row['linear']['T1']['chosen'][0]:.2f} oracle {row['linear']['T1']['oracle'][0]:.2f} all10 "
              f"{row['linear']['T1']['all10'][0]:.2f} | refit {dep:.3f} vs logged {row['logged_held_contrast']:.3f}",
              flush=True)
        print("      own R2 from the chosen chart (T1): "
              + " ".join(f"{name} {x:.2f}" for name, x in zip(NAMES, row["own_r2_T1"]["chosen"]))
              + "\n      own R2 from the oracle chart (T1): "
              + " ".join(f"{name} {x:.2f}" for name, x in zip(NAMES, row["own_r2_T1"]["oracle"])), flush=True)

    rows = list(report.values())
    below = int(sum(r["rotated"]["oracle"] < r["contrast"]["chosen"] for r in rows))
    below_opt = int(sum(r["rotated"]["oracle_best_on_test"] < r["contrast"]["chosen"] for r in rows))
    above_null = int(sum(r["rotated"]["oracle"] > np.percentile(r["null"]["oracle"], 95) for r in rows))
    random_below = int(sum(min(r["rotated"]["random"]) < r["rotated"]["oracle"] for r in rows))
    lowest = [NAMES[int(np.argmin(r["own_r2_T1"]["chosen"]))] for r in rows]
    print(f"\nrotated oracle below chosen in {below} of 10 (best restart on test: {below_opt}); rotated oracle above "
          f"its QR basis's exact-independence null's 95th percentile in {above_null} of 10; codes where some rotated "
          f"random subspace is below the rotated oracle: {random_below} of 10")
    print("the own part the chosen chart reads worst, by code: " + " ".join(lowest))
    report["summary"] = {"rotated_oracle_below_chosen": below, "rotated_oracle_best_on_test_below_chosen": below_opt,
                         "rotated_oracle_above_null95": above_null, "codes_with_rotated_random_below_oracle":
                         random_below, "chosen_worst_own_part": lowest}
    Path(out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
