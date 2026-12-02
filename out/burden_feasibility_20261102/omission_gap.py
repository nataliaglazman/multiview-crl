"""What can one scan still predict about the other once the code is known? No training.

For a frozen warm.py run and a direction (T1 -> FLAIR, then FLAIR -> T1): H is the source view's pooled TailCode
features (the head's input), Z its exported code (the head's output, a function of H), and Y a label-free target from
the other view. Because Z is a function of H, under squared error

    R(Z) - R(H) = E || E[Y|H] - E[Y|Z] ||^2,

where R(.) is the least achievable prediction error: the gap is exactly the other-view variation the pooled features
predict and the code has dropped. Two targets:

  image    the other view's normative residual (the bank's *_res arrays), 8^3 block means, whitened to 32 principal
           components on training subjects: fixed, the same for every run
  gap      the other view's backbone GAP from the same run (what --predict-weight predicts), whitened the same way

Predictors. g_Z: a ridge (penalty by internal CV) and a one-hidden-layer MLP (128, early stopping on validation
subjects) on Z, the better on validation kept, so a weak decoder on the code cannot manufacture a gap. g_H = g_Z + r,
where r(H) is fitted to g_Z's residuals (out-of-fold on training subjects): a ridge or an MLP on H, the better on
validation, and r = 0 if neither beats it there. g_H is still a function of H, so the identity holds; building it on
g_Z keeps a hard-to-fit H (448 heavy-tailed features) from making the gap negative. H is standardized and clipped at
5 SD on training subjects. Scored on the 1,000 test subjects; the gap is a share of Y's total variance, with a 95%
bootstrap interval over test subjects.

(First pass, 25 Nov, discarded before reading: separate predictors from H and from Z. On H the MLP extrapolated
wildly on test subjects and even ridge fell below Z, so the gaps were negative; the pooled target was dominated by
rare tail features. That pass is the estimation failure the identity warns about, not a result.)

The omitted signal, per test subject, is D = r(H) = g_H(H) - g_Z(Z). Scoring only (labels used here and nowhere above): the
held-out R2 that D adds over Z (5-fold ridge on [Z, D] minus on Z) for each factor's own part and the factor itself,
the lesion centre, and both views' style (gain, bias, noise level; banks draw them independently per view, so only
shared content can be predicted across views). Beside it, what H adds over Z: the head's whole loss, cross-view
predictable or not.

Reading rules, fixed before any result (25 Nov; unchanged by the estimator fix, the 'pooled' target is now 'gap'):
  1. Omission: the image-target gap's bootstrap interval lies above 0.
  2. Content, not nuisance: D adds at least .05 R2 over Z to burden's or ventricle's own part in both views, and at
     most .02 to every style target.
  3. Label-free flag: across stage 64's five from-scratch 8-unit codes (every 500), the two that do not hold all seven
     own parts (seeds 42 and 4) both have a larger gap than each of the three that do (2, 3, 5), in at least 3 of the
     4 (direction x target) cells.
  4. Decision: a training arm that predicts D from the code is worth building only if rule 2 holds in the codes that
     fail (seeds 42 and 4), since that is where the missing anatomy is.
Expectation, written before: the gap is small for the pooled target (training already makes the code predict the
other view's whitened GAP) and larger for the image target; larger in seeds 42 and 4, carrying ventricle's and burden's
own parts there; style near 0.

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. python \\
        out/burden_feasibility_20261102/omission_gap.py OUT_JSON RUN [RUN ...]
    python out/burden_feasibility_20261102/omission_gap.py --self-test
"""

import argparse
import glob
import json
import warnings
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
VIEWS = ("t1", "flair")
COMPONENTS = 32
BLOCK = 8
BOOT = 1000


def block_means(arr, n, block=BLOCK, chunk=100):
    """(n, block^3) means of each 64^3 volume over a block^3 grid of equal cubes."""
    side = arr.shape[-1] // block
    out = np.empty((n, block**3), dtype=np.float64)
    for s in range(0, n, chunk):
        x = np.asarray(arr[s : s + chunk], dtype=np.float64).reshape(-1, block, side, block, side, block, side)
        out[s : s + chunk] = x.mean((2, 4, 6)).reshape(len(x), -1)
    return out


def whitener(train, k=COMPONENTS):
    """PCA on standardized training rows: a map to the top k components, each scaled to unit training variance."""
    mean, sd = train.mean(0), train.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    z = (train - mean) / sd
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    k = min(k, len(s))
    scale = s[:k] / np.sqrt(len(z))
    return lambda x: ((x - mean) / sd) @ vt[:k].T / scale


def ridge_fit(x_tr, y_tr):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))).fit(x_tr, y_tr).predict


def mlp_fit(x_tr, y_tr, x_va, y_va, seed=0, hidden=128, epochs=600, patience=40):
    import torch

    torch.manual_seed(seed)
    mean, sd = x_tr.mean(0), x_tr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    t = lambda a: torch.tensor((a - mean) / sd, dtype=torch.float32)
    xt, xv = t(x_tr), t(x_va)
    yt, yv = (torch.tensor(a, dtype=torch.float32) for a in (y_tr, y_va))
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, yt.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    gen = torch.Generator().manual_seed(seed)
    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(xt), generator=gen).split(128):
            opt.zero_grad()
            ((net(xt[idx]) - yt[idx]) ** 2).mean().backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            loss = float(((net(xv) - yv) ** 2).mean())
        if loss < best - 1e-5:
            best, wait = loss, 0
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    net.eval()

    def predict(x):
        with torch.no_grad():
            return net(t(x)).numpy().astype(np.float64)

    return predict


def best_predictor(x, y, seed=0):
    """Ridge and MLP fitted on train, the better on validation kept; returns its test prediction and choice."""
    fits = {"ridge": ridge_fit(x["train"], y["train"]), "mlp": mlp_fit(x["train"], y["train"], x["val"], y["val"], seed)}
    val = {name: float(((f(x["val"]) - y["val"]) ** 2).sum()) for name, f in fits.items()}
    name = min(val, key=val.get)
    return fits[name], name, {k: 1 - v / float(((y["val"] - y["val"].mean(0)) ** 2).sum()) for k, v in val.items()}


def clipper(train, limit=5.0):
    mean, sd = train.mean(0), train.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return lambda x: np.clip((x - mean) / sd, -limit, limit)


def omission(h, z, y, seed=0, folds=5):
    """g_Z on Z; r on clipped H fitted to g_Z's out-of-fold training residuals; returns test predictions of g_Z and of
    g_H = g_Z + r, and the choices."""
    from sklearn.model_selection import KFold

    gz, choice_z, val_z = best_predictor(z, y, seed)
    oof = np.empty_like(y["train"])
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(z["train"]):
        sub = {"train": z["train"][tr], "val": z["val"], "test": z["train"][te]}
        f, _, _ = best_predictor(sub, {"train": y["train"][tr], "val": y["val"], "test": y["train"][te]}, seed)
        oof[te] = f(z["train"][te])
    clip = clipper(h["train"])
    hc = {s: clip(h[s]) for s in SPLITS}
    res = {"train": y["train"] - oof, "val": y["val"] - gz(z["val"])}
    fits = {
        "ridge": ridge_fit(hc["train"], res["train"]),
        "mlp": mlp_fit(hc["train"], res["train"], hc["val"], res["val"], seed),
    }
    val = {name: float(((f(hc["val"]) - res["val"]) ** 2).sum()) for name, f in fits.items()}
    val["none"] = float((res["val"] ** 2).sum())
    choice_h = min(val, key=val.get)
    r = (lambda x: np.zeros((len(x), y["train"].shape[1]))) if choice_h == "none" else fits[choice_h]
    pz = gz(z["test"])
    d = r(hc["test"])
    scale = float(((y["val"] - y["val"].mean(0)) ** 2).sum())
    return pz, pz + d, d, {"z": choice_z, "h_residual": choice_h, "val_r2_z": val_z,
                           "val_residual_gain": {k: (val["none"] - v) / scale for k, v in val.items()}}


def gap_stats(y, pred_h, pred_z, rng):
    """Held-out R2 from H and from Z (pooled over target dimensions), the gap, and a bootstrap 95% interval."""
    total = ((y - y.mean(0)) ** 2).sum(1)
    eh, ez = ((y - pred_h) ** 2).sum(1), ((y - pred_z) ** 2).sum(1)
    gap = (ez.sum() - eh.sum()) / total.sum()
    boot = []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        boot.append((ez[i].sum() - eh[i].sum()) / total[i].sum())
    return {
        "r2_h": float(1 - eh.sum() / total.sum()),
        "r2_z": float(1 - ez.sum() / total.sum()),
        "gap": float(gap),
        "gap_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    }


def cv_r2(x, y):
    import own_variation

    return own_variation.ridge(x, y)


def characterise(z, d, h, targets):
    """Per target: R2 from Z, and what D and H each add over Z (5-fold ridge, test subjects)."""
    out = {}
    for name, y in targets.items():
        base = cv_r2(z, y)
        out[name] = {
            "z": base,
            "d_adds": cv_r2(np.column_stack([z, d]), y) - base,
            "h_adds": cv_r2(np.column_stack([z, h]), y) - base,
        }
    return out


def style_cache(root, n):
    name = f"style_{Path(root).name}_{n}.npz"
    found = sorted(glob.glob(str(Path(__file__).parent / "causal" / "*" / name)))
    return Path(found[0]) if found else Path(__file__).parent / "causal" / name


def load_features(run, device):
    import code_audit
    import warm

    report, model, pool, residual, step = code_audit.load_run(run, device)
    a = report["args"]
    if pool is None:
        raise SystemExit(f"{run.name}: needs a TailCode head (--pool tail or gapnorm)")
    out = {"step": step, "bank": a["bank"], "t1key": a["t1key"], "units": pool.units}
    for split in SPLITS:
        n = int(a.get("test_subjects", 1000)) if split == "test" else None
        bank = warm.Bank(a["bank"], split, a["t1key"], n, residual)
        f = warm.features(model, bank, device, pool=pool)
        out[split] = {"h": f["pooled"], "z": f["code"], "gap": f["gap"], "zc": bank.zc, "n": len(bank)}
    return out


def image_targets(root, t1key, sizes, cache):
    if cache.exists():
        saved = np.load(cache)
        return {s: [saved[f"{s}_{v}"] for v in VIEWS] for s in SPLITS}
    out = {}
    for split in SPLITS:
        out[split] = [
            block_means(np.load(f"{root}/{split}_{key}_res.npy", mmap_mode="r"), sizes[split]) for key in (t1key, "flair")
        ]
    np.savez(cache, **{f"{s}_{v}": out[s][i] for s in SPLITS for i, v in enumerate(VIEWS)})
    return out


def assess(run, device, out_dir):
    import bank as B
    import batch_price
    import causal_bundle
    import style_audit

    data = load_features(run, device)
    root = data["bank"]
    sizes = {s: data[s]["n"] for s in SPLITS}
    images = image_targets(root, data["t1key"], sizes, out_dir / f"image_{Path(root).name}_{data['t1key']}.npz")
    columns = list(B.CAUSAL_FACTORS)
    names = [B.CAUSAL_FACTORS[c] for c in columns]
    zc = data["test"]["zc"]
    own = causal_bundle.own_noise(zc, root, columns)
    cells = np.load(f"{root}/test_cells.npy", mmap_mode="r")[: sizes["test"]]
    centre = batch_price.lesion_centroid(cells)
    _, styles = style_audit.bank_styles(root, sizes["test"], style_cache(root, sizes["test"]))
    targets = {f"{n} own": own[:, j] for j, n in enumerate(names)}
    targets.update({n: zc[:, c] for n, c in zip(names, columns)})
    targets.update({f"lesion {ax}": centre[:, j] for j, ax in enumerate("xyz")})
    rng = np.random.default_rng(0)
    result = {"step": data["step"], "bank": root, "units": data["units"], "directions": {}}
    for src in range(2):
        dst = 1 - src
        key = f"{VIEWS[src]}->{VIEWS[dst]}"
        tgt = dict(targets)
        for k, name in enumerate(style_audit.STYLE):
            tgt[f"{VIEWS[src]} {name}"] = styles[src][:, k]
            tgt[f"{VIEWS[dst]} {name}"] = styles[dst][:, k]
        x = {"h": {s: data[s]["h"][src] for s in SPLITS}, "z": {s: data[s]["z"][src] for s in SPLITS}}
        result["directions"][key] = {}
        for target in ("image", "gap"):
            raw = {s: images[s][dst] if target == "image" else data[s]["gap"][dst] for s in SPLITS}
            w = whitener(raw["train"])
            y = {s: w(raw[s]) for s in SPLITS}
            pred_z, pred_h, d, choice = omission(x["h"], x["z"], y)
            ev = np.linalg.eigvalsh(np.cov(d.T))[::-1] / ((y["test"] - y["test"].mean(0)) ** 2).sum(1).mean()
            row = gap_stats(y["test"], pred_h, pred_z, rng)
            row.update(
                {
                    "predictor": choice,
                    "spectrum": [float(v) for v in ev[:8]],
                    "read": characterise(x["z"]["test"], d, x["h"]["test"], tgt),
                }
            )
            result["directions"][key][target] = row
            np.savez(out_dir / f"d_{run.name}_{key.replace('->', '_')}_{target}.npz", d=d, z=x["z"]["test"],
                     style_src=styles[src], style_dst=styles[dst], zc=zc, own=own, centre=centre)
    return result


def show(name, row):
    print(f"{name}  step {row['step']}, {row['units']} units")
    for key, cells in row["directions"].items():
        for target, r in cells.items():
            lo, hi = r["gap_ci"]
            p = r["predictor"]
            print(
                f"  {key:12s} {target:6s} R2 from H {r['r2_h']:.3f} (Z + {p['h_residual']}), from Z {r['r2_z']:.3f} ({p['z']}), "
                f"gap {r['gap']:.4f} [{lo:.4f}, {hi:.4f}]; D spectrum " + " ".join(f"{v:.4f}" for v in r["spectrum"][:4])
            )
            keys = [k for k in r["read"] if k.endswith(" own")]
            print("      own part      Z    +D    +H : " + "  ".join(
                f"{k[:-4]} {r['read'][k]['z']:.2f} {r['read'][k]['d_adds']:+.2f} {r['read'][k]['h_adds']:+.2f}" for k in keys))
            rest = [k for k in r["read"] if not k.endswith(" own") and ("lesion" in k or any(s in k for s in ("gain", "bias", "noise")))]
            print("      nuisance  +D : " + "  ".join(f"{k} {r['read'][k]['d_adds']:+.3f}" for k in rest))


def self_test():
    """The identity on a toy where E[Y|H] and E[Y|Z] are known: Z drops one of H's two shared directions."""
    rng = np.random.default_rng(1)
    n = 6000
    a, b = rng.standard_normal((2, n))
    h = np.column_stack([a, b, rng.standard_normal((n, 6))])
    z = h[:, :1] + 0.0
    y = np.column_stack([a, 0.5 * b]) + 0.5 * rng.standard_normal((n, 2))
    idx = {"train": slice(0, 3000), "val": slice(3000, 4000), "test": slice(4000, n)}
    X = lambda m: {s: m[i] for s, i in idx.items()}
    pred_z, pred_h, d, _ = omission(X(h), X(z), X(y))
    r = gap_stats(y[idx["test"]], pred_h, pred_z, np.random.default_rng(0))
    total = ((y[idx["test"]] - y[idx["test"]].mean(0)) ** 2).sum(1).mean()
    truth = 0.25 / total
    assert abs(r["gap"] - truth) < 0.02, (r, truth)
    gained = cv_r2(np.column_stack([z[idx["test"]], d]), b[idx["test"]]) - cv_r2(z[idx["test"]], b[idx["test"]])
    assert gained > 0.9, gained
    print(f"self-test ok: gap {r['gap']:.4f} against {truth:.4f}; D adds {gained:.2f} R2 to the dropped direction")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_json", type=Path, nargs="?")
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    if a.self_test:
        self_test()
        return
    import warm

    device = warm.pick_device()
    results = json.loads(a.out_json.read_text()) if a.out_json.exists() else {}
    for run in a.runs:
        if run.name not in results:
            results[run.name] = assess(run, device, a.out_json.parent)
            a.out_json.write_text(json.dumps(results, indent=1))
        show(run.name, results[run.name])


if __name__ == "__main__":
    main()
