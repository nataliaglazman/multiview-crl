"""Stage 104 (rules in HANDOFF.md section 6, written before any of its results): an exogenous chart. No training.

For each of stage 97's ten 10-unit codes: chart_check's step 1 (shared_variates, rng 0); then 7 orthonormal directions
W of the variates, shared by the two views, minimizing a cross-cumulant contrast among the projected coordinates (the
squared cross-cumulants E[y_i y_j^2], k_iijj, k_iiij and E[y_i y_j y_k], all zero for independent coordinates) on the
fitting subjects, full batch; 10 restarts, keeping the one with the lowest contrast on the held-out training subjects
(no labels). HSIC, the first choice, was too flat in a code check on made-up data (HANDOFF, stage 104's change). Each view's test variates times W are read on the 1,000 test subjects
with stage 96's readouts (the hold rule's linear readout and its kernel ridge twin: last value and ventricle-burden
worst). Described: PCA to 7 directions of the same variates, and stage 97's standard 7- and 8-unit charts (a.json).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python out/burden_feasibility_20261102/causal/stage104/exogenous_chart.py OUT.json > OUT.txt
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "causal" / "stage96"))
import chart_check as C  # noqa: E402
import nonlinear_complete as NC  # noqa: E402
import pool_check  # noqa: E402

P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100"
SEEDS = range(66, 76)
UNITS, RESTARTS, STEPS, LR = 7, 10, 1500, 0.02
TRIPLES = torch.tensor(list(itertools.combinations(range(UNITS), 3)))
HOLD = 0.40


def dependence(y):
    """The cross-cumulant contrast of y (n, m): squared E[y_i y_j^2], k_iijj / 2, k_iiij and E[y_i y_j y_k] off the
    diagonal, after standardizing each column. All vanish for independent coordinates."""
    y = (y - y.mean(0)) / y.std(0)
    n, m = y.shape
    off = ~torch.eye(m, dtype=torch.bool)
    cov = (y.T @ y) / n
    c3 = (y.T @ y**2) / n
    c4 = (y.T**2 @ y**2) / n - 1 - 2 * cov**2
    c31 = (y.T**3 @ y) / n - 3 * cov
    tri = (y[:, TRIPLES[:, 0]] * y[:, TRIPLES[:, 1]] * y[:, TRIPLES[:, 2]]).mean(0)
    return (c3[off] ** 2).sum() + (c4[off] ** 2).sum() / 2 + (c31[off] ** 2).sum() + (tri**2).sum()


def orthonormal(a, units):
    return torch.matrix_exp(a - a.T)[:units]


def fit_w(fit_rows, held_rows, seed):
    torch.manual_seed(seed)
    k = fit_rows.shape[1]
    a = torch.nn.Parameter(0.5 * torch.randn(k, k))
    opt = torch.optim.Adam([a], lr=LR)
    for _ in range(STEPS):
        loss = dependence(fit_rows @ orthonormal(a, UNITS).T)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        w = orthonormal(a, UNITS)
        held = float(dependence(held_rows @ w.T))
    return w, held


def holds(read):
    return all(read[v][0] >= HOLD and read[v][1] >= HOLD for v in ("T1", "FLAIR"))


def main(out):
    torch.set_num_threads(3)
    stage97 = json.loads((HERE / "causal" / "stage97" / "a.json").read_text())
    report = {}
    for s in SEEDS:
        run = f"{P}_s{s}"
        export = np.load(pool_check.POOL / f"{run}.npz")
        bundle = np.load(HERE / "causal" / f"{run}.npz")
        own = bundle["z_own"].astype(np.float64)
        train, test = export["code_train"].astype(np.float64), export["code_test"].astype(np.float64)
        u_train, u_test, fit, held, shared = C.shared_variates(train, test, np.random.default_rng(0))
        fit_rows = torch.as_tensor(np.concatenate([u_train[0, fit], u_train[1, fit]]), dtype=torch.float32)
        held_rows = torch.as_tensor(np.concatenate([u_train[0, held], u_train[1, held]]), dtype=torch.float32)
        fits = [fit_w(fit_rows, held_rows, r) for r in range(RESTARTS)]
        w, dep = min(fits, key=lambda x: x[1])
        w = w.numpy().astype(np.float64)
        exo = {view: u_test[v] @ w.T for v, view in enumerate(("T1", "FLAIR"))}
        cov = np.cov(np.concatenate([u_train[0, fit], u_train[1, fit]]).T)
        pca = np.linalg.eigh(cov)[1][:, ::-1][:, :UNITS]
        pcs = {view: u_test[v] @ pca for v, view in enumerate(("T1", "FLAIR"))}
        rows = {}
        for name, codes in (("exogenous", exo), ("pca", pcs)):
            reads = {}
            for view in ("T1", "FLAIR"):
                r = NC.readouts(codes[view], own)
                reads[view] = {"linear": r["linear"], "kernel": r["kernel"]}
            rows[name] = {
                "linear": {v: reads[v]["linear"] for v in reads},
                "kernel": {v: reads[v]["kernel"] for v in reads},
            }
            rows[name]["holds_linear"] = holds(rows[name]["linear"])
            rows[name]["holds_kernel"] = holds(rows[name]["kernel"])
        corr = np.abs(np.corrcoef(exo["T1"].T, own.T)[:UNITS, UNITS:])
        report[f"s{s}"] = {
            "run": run,
            "kept": shared["kept"],
            "dependence_held": [f[1] for f in fits],
            "chosen_dependence": dep,
            **rows,
            "exogenous_max_corr_with_one_own_part": corr.max(1).round(3).tolist(),
            "standard_u7": {"linear": stage97[f"c7_s{s}"].get("holds_linear"), "kernel": stage97[f"c7_s{s}"].get("holds_kernel")},
            "standard_u8": {"linear": stage97[f"c8_s{s}"].get("holds_linear"), "kernel": stage97[f"c8_s{s}"].get("holds_kernel")},
        }
        e = rows["exogenous"]
        print(
            f"s{s}: kept {shared['kept']}, dependence {dep:.4f} | exogenous linear "
            + " ".join(f"{v} {e['linear'][v][0]:.2f}/{e['linear'][v][1]:.2f}" for v in ("T1", "FLAIR"))
            + f" ({'holds' if e['holds_linear'] else 'fails'}), kernel "
            + " ".join(f"{v} {e['kernel'][v][0]:.2f}" for v in ("T1", "FLAIR"))
            + f" ({'complete' if e['holds_kernel'] else 'not'}) | pca linear "
            + ("holds" if rows["pca"]["holds_linear"] else "fails")
            + f" | standard u7 linear {'holds' if report[f's{s}']['standard_u7']['linear'] else 'fails'}",
            flush=True,
        )
    x1 = sum(r["exogenous"]["holds_linear"] for r in report.values())
    x2 = sum(r["exogenous"]["holds_kernel"] for r in report.values())
    v1 = "works" if x1 >= 8 else "fails" if x1 <= 6 else "unresolved"
    v2 = "works" if x2 >= 9 else "fails" if x2 <= 7 else "unresolved"
    pca_lin = sum(r["pca"]["holds_linear"] for r in report.values())
    std7 = sum(bool(r["standard_u7"]["linear"]) for r in report.values())
    std8 = sum(bool(r["standard_u8"]["linear"]) for r in report.values())
    print(f"\nX1, linear readability at |C| (exogenous chart holds linearly in {x1} of 10): {v1}")
    print(f"X2, keeps the content (complete read non-linearly in {x2} of 10): {v2}")
    print(f"described: PCA to 7 holds linearly in {pca_lin} of 10; stage 97's standard charts: 7 units {std7}, 8 units {std8}")
    report["rules"] = {"X1": [x1, v1], "X2": [x2, v2], "pca_linear": pca_lin, "standard_u7_linear": std7,
                       "standard_u8_linear": std8}
    Path(out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
