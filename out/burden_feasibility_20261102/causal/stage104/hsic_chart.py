"""Stage 104 B (rules in HANDOFF.md section 6, written before any of its fits): an HSIC chart. No encoder training.

Stage 97's 7-unit chart (chart_check's steps 1 and 2, unchanged) with lam times the summed pairwise HSIC of its 7 units
added to each batch's rebuild loss (each unit standardized within the batch, Gaussian kernel of width 1, the biased
estimator); early stopping and the kept restart use the held-out total. lam is calibrated without labels on stage
97's standard charts: the median over the ten codes of the kept held-out rebuild loss over the units' mean batch HSIC
(20 batches of 256 training rows). Arms: B1 lam1, B2 10 lam1. Scored as stage 97 (stage 96's readouts, both views).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. python \
        out/burden_feasibility_20261102/causal/stage104/hsic_chart.py {calibrate | check | arm LABEL MULTIPLIER | verdict}
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "causal" / "stage96"))
import chart_check as C  # noqa: E402
import nonlinear_complete as NC  # noqa: E402
import pool_check  # noqa: E402

P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100"
SEEDS = range(66, 76)
UNITS, RESTARTS, WIDTH, HOLD = 7, 5, 1.0, 0.40
CHARTS = HERE / "causal" / "stage82" / "charts"
STAGE97 = HERE / "causal" / "stage97"
VIEWS = ("T1", "FLAIR")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def hsic_sum(y, width=WIDTH):
    """Summed pairwise HSIC (biased estimator, Gaussian kernel) among the columns of y (n, m), each standardized."""
    y = (y - y.mean(0)) / (y.std(0) + 1e-8)
    n = y.shape[0]
    k = torch.exp(-((y.T[:, :, None] - y.T[:, None, :]) ** 2) / (2 * width**2))
    k = k - k.mean(1, keepdim=True) - k.mean(2, keepdim=True) + k.mean((1, 2), keepdim=True)
    flat = k.reshape(k.shape[0], -1)
    gram = flat @ flat.T
    return (gram.sum() - gram.diagonal().sum()) / 2 / (n - 1) ** 2


def fit_chart(u_train, fit, held, seed, lam, epochs=4000, patience=300, batch=256):
    """chart_check.fit_chart with lam times the units' summed pairwise HSIC added (lam 0: the same computation)."""
    k = u_train.shape[-1]
    torch.manual_seed(seed)
    enc, dec = C.mlp([k, 128, 128, UNITS]).to(DEVICE), C.mlp([UNITS, 128, 128, k]).to(DEVICE)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    x = torch.tensor(np.concatenate([u_train[0, fit], u_train[1, fit]]), dtype=torch.float32, device=DEVICE)
    xv = torch.tensor(np.concatenate([u_train[0, held], u_train[1, held]]), dtype=torch.float32, device=DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, state, wait, parts = np.inf, None, 0, None
    for _ in range(epochs):
        enc.train(), dec.train()
        for idx in torch.randperm(len(x), generator=gen).split(batch):
            xb = x[idx.to(DEVICE)]
            if lam:
                z = enc(xb)
                loss = ((dec(z) - xb) ** 2).mean() + lam * hsic_sum(z)
            else:
                loss = ((dec(enc(xb)) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        enc.eval(), dec.eval()
        with torch.no_grad():
            zv = enc(xv)
            rebuild = float(((dec(zv) - xv) ** 2).mean())
            dep = float(hsic_sum(zv)) if lam else 0.0
            val = rebuild + lam * dep
        if val < best - 1e-6:
            best, wait, parts = val, 0, (rebuild, dep)
            state = ({k_: v.clone() for k_, v in enc.state_dict().items()},
                     {k_: v.clone() for k_, v in dec.state_dict().items()})
        else:
            wait += 1
            if wait >= patience:
                break
    enc.load_state_dict(state[0]), dec.load_state_dict(state[1])
    return enc, dec, best, parts


def data(seed):
    run = f"{P}_s{seed}"
    export = np.load(pool_check.POOL / f"{run}.npz")
    bundle = np.load(HERE / "causal" / f"{run}.npz", allow_pickle=True)
    train, test = export["code_train"].astype(np.float64), export["code_test"].astype(np.float64)
    u_train, u_test, fit, held, _ = C.shared_variates(train, test, np.random.default_rng(0))
    return u_train, u_test, fit, held, bundle["z_own"].astype(np.float64), bundle["z_content"].astype(np.float64)


def test_hsic(code):
    with torch.no_grad():
        return float(hsic_sum(torch.as_tensor(np.concatenate(code), dtype=torch.float32, device=DEVICE)))


def max_corr(units, targets):
    m = units.shape[1]
    return np.abs(np.corrcoef(units.T, targets.T)[:m, m:]).max(1).round(3).tolist()


def calibrate():
    charts = json.loads((STAGE97 / "chart_u7.json").read_text())
    rng = np.random.default_rng(104)
    rows = {}
    for s in SEEDS:
        label = f"s97_c10_f97_s{s}"
        z = np.load(CHARTS / f"{label}_u7.npz")["code_train"]
        z = np.concatenate([z[0], z[1]])
        with torch.no_grad():
            hs = [float(hsic_sum(torch.as_tensor(z[rng.choice(len(z), 256, replace=False)], dtype=torch.float32)))
                  for _ in range(20)]
        loss = min(charts[label]["restart_losses"])
        rows[label] = {"held_rebuild": loss, "batch_hsic": float(np.mean(hs)), "ratio": loss / float(np.mean(hs))}
        print(f"{label}: kept held rebuild {loss:.4f}, mean batch HSIC {np.mean(hs):.4f}, ratio {rows[label]['ratio']:.4g}")
    lam1 = float(np.median([r["ratio"] for r in rows.values()]))
    print(f"lambda1 (median ratio) = {lam1:.4g}")
    (OUT / "hsic_calibration.json").write_text(json.dumps({"lambda1": lam1, "codes": rows}, indent=1))


def check():
    u_train, u_test, fit, held, _, _ = data(66)
    logged = json.loads((STAGE97 / "chart_u7.json").read_text())["s97_c10_f97_s66"]["restart_losses"]
    fits = [fit_chart(u_train, fit, held, r, 0.0) for r in range(RESTARTS)]
    losses = [f[2] for f in fits]
    code = C.encode(fits[int(np.argmin(losses))][0], u_test, DEVICE)
    saved = np.load(CHARTS / "s97_c10_f97_s66_u7.npz")["code_test"]
    loss_gap, code_gap = max(abs(a - b) for a, b in zip(losses, logged)), float(np.abs(code - saved).max())
    ok = loss_gap < 1e-6 and code_gap < 1e-5
    print(f"restart losses {' '.join(f'{x:.6f}' for x in losses)}\nstage 97 logged {' '.join(f'{x:.6f}' for x in logged)}")
    print(f"largest loss gap {loss_gap:.2e}, largest test-code gap {code_gap:.2e}: {'reproduces' if ok else 'DIFFERS, stop'}")
    return 0 if ok else 1


def arm(label, multiplier):
    lam = json.loads((OUT / "hsic_calibration.json").read_text())["lambda1"] * multiplier
    standard = json.loads((STAGE97 / "a.json").read_text())
    charts = json.loads((STAGE97 / "chart_u7.json").read_text())
    report = {"lambda": lam, "multiplier": multiplier, "codes": {}}
    for s in SEEDS:
        u_train, u_test, fit, held, own, content = data(s)
        fits = [fit_chart(u_train, fit, held, r, lam) for r in range(RESTARTS)]
        totals = [f[2] for f in fits]
        kept = int(np.argmin(totals))
        enc, dec, _, (rebuild, dep) = fits[kept]
        code = C.encode(enc, u_test, DEVICE)
        reads = {v: NC.readouts(code[j], own) for j, v in enumerate(VIEWS)}
        std_code = np.load(CHARTS / f"s97_c10_f97_s{s}_u7.npz")["code_test"]
        row = {
            "restart_totals": totals, "restart_parts": [list(f[3]) for f in fits], "kept": kept,
            "held_rebuild": rebuild, "held_hsic": dep,
            "linear": {v: reads[v]["linear"] for v in VIEWS}, "kernel": {v: reads[v]["kernel"] for v in VIEWS},
            "test_hsic": test_hsic(code), "test_hsic_standard": test_hsic(std_code),
            "rebuild": C.rebuild_certificate(enc, dec, u_test, DEVICE),
            "rebuild_standard": charts[f"s97_c10_f97_s{s}"]["certificate"],
            "own_corr": max_corr(code[0], own), "factor_corr": max_corr(code[0], content),
            "own_corr_standard": max_corr(std_code[0], own), "factor_corr_standard": max_corr(std_code[0], content),
            "standard": {"linear": standard[f"c7_s{s}"]["holds_linear"], "kernel": standard[f"c7_s{s}"]["holds_kernel"]},
        }
        row["holds_linear"] = all(min(row["linear"][v]) >= HOLD for v in VIEWS)
        row["holds_kernel"] = all(min(row["kernel"][v]) >= HOLD for v in VIEWS)
        report["codes"][f"s{s}"] = row
        print(f"s{s}: kept restart {kept} (held rebuild {rebuild:.4f}, HSIC {dep:.4f}) | linear "
              + " ".join(f"{v} {row['linear'][v][0]:.2f}/{row['linear'][v][1]:.2f}" for v in VIEWS)
              + f" ({'holds' if row['holds_linear'] else 'fails'}; standard {'holds' if row['standard']['linear'] else 'fails'})"
              + " | kernel " + " ".join(f"{v} {row['kernel'][v][0]:.2f}/{row['kernel'][v][1]:.2f}" for v in VIEWS)
              + f" ({'complete' if row['holds_kernel'] else 'not'}) | test HSIC {row['test_hsic']:.3f} (standard "
              f"{row['test_hsic_standard']:.3f}) | rebuild {row['rebuild']['mean']:.4f} (standard "
              f"{row['rebuild_standard']['mean']:.4f}) | units' best |corr| own {np.mean(row['own_corr']):.2f} factor "
              f"{np.mean(row['factor_corr']):.2f} (standard {np.mean(row['own_corr_standard']):.2f} / "
              f"{np.mean(row['factor_corr_standard']):.2f})", flush=True)
    rows = report["codes"].values()
    x1, x2 = sum(r["holds_linear"] for r in rows), sum(r["holds_kernel"] for r in rows)
    v1 = "works" if x1 >= 8 else "fails" if x1 <= 6 else "unresolved"
    v2 = "works" if x2 >= 9 else "fails" if x2 <= 7 else "unresolved"
    report["rules"] = {"X1": [x1, v1], "X2": [x2, v2]}
    print(f"\narm {label} (lambda {lam:.4g}): X1 linear readability {x1} of 10: {v1}; X2 complete {x2} of 10: {v2}")
    (OUT / f"hsic_{label.lower()}.json").write_text(json.dumps(report, indent=1))


def verdict():
    arms = {a: json.loads((OUT / f"hsic_{a.lower()}.json").read_text())["rules"] for a in ("B1", "B2")}
    for a, r in arms.items():
        print(f"arm {a}: X1 {r['X1'][0]} of 10 ({r['X1'][1]}), X2 {r['X2'][0]} of 10 ({r['X2'][1]})")
    passed = [a for a, r in arms.items() if r["X1"][1] == "works" and r["X2"][1] == "works"]
    print("the HSIC chart works (" + ", ".join(passed) + "; two arms tried)" if passed else "no arm passes both rules")


if __name__ == "__main__":
    torch.set_num_threads(2)
    cmd = sys.argv[1]
    if cmd == "calibrate":
        calibrate()
    elif cmd == "check":
        sys.exit(check())
    elif cmd == "arm":
        arm(sys.argv[2], float(sys.argv[3]))
    else:
        verdict()
