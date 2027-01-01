"""Is the faint spot in the layer before the code? Saved simulated networks, no training. Read on the 1,000 test people (none trained on), five folds, one reader for every input:
kernel ridge, linear or Gaussian kernel, kernel and penalty chosen per factor by 3-fold CV inside the fitting people.
Inputs: code; map (the 4 x 4 x 4 x 64 numbers before the last linear map); map cut to the code's width by principal components; the same three from the untrained start.
Run from the repo root with stage 267 first on PYTHONPATH.   python layer_sim.py OUT.json"""
import glob, json, os, re, sys, tempfile
from pathlib import Path
import numpy as np, torch
D = Path("out/burden_feasibility_20261102")
sys.path[:0] = [str(D / "causal/stage277")]
import bundle277 as B
import warm
from sklearn.model_selection import KFold

_load = np.load
np.load = lambda f, *k, **w: _load(str(f).replace("s302a_cube_s352/", "s302a_cube/").replace("out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_s302a_cube", "/data/natalia/stage384_trial/cube_test") if isinstance(f, (str, Path)) else f, *k, **w)  # the cube scans, rebuilt for the test people
DEV, ALPHA, GAMMA = "cuda", torch.logspace(-4, 3, 15, dtype=torch.float64).tolist(), (0.03, 0.1, 0.3, 1.0, 3.0)
BASE = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_"
ARMS = {"whole, 11 units, look-alike, s302a": ("s302a_codebatch_predict0_c11_20k", "stage302", ""), "whole, 11 units, random, s302a": ("s302a_nb1999_codebatch_predict0_c11_20k", "stage302", ""),
        "cube, look-alike, s302a": ("s302a_cube_codebatch_predict0_c8_20k", "stage302", ""), "cube, random, s302a": ("s302a_cube_nb1999_codebatch_predict0_c8_20k", "stage302", ""),
        "cube, autoencoder, s302a": ("s302a_cube_nb1999_codebatch_predict0_c8_20k_reconly", "stage352", ""),
        "whole, 128 units, look-alike, s326a40": ("s326a40_codebatch_predict0_c128_50k", "stage326", ".s50000"), "whole, 128 units, random, s326a40": ("s326a40_nb1999_codebatch_predict0_c128_50k", "stage326", ".s50000"),
        "whole, 11 units, look-alike, s326a40": ("s326a40_codebatch_predict0_c11_50k", "stage326", ".s50000")}


def ks(x):
    x = torch.as_tensor(x, dtype=torch.float64, device=DEV)
    lin = x @ x.T
    d = (lin.diag()[:, None] + lin.diag()[None] - 2 * lin).clamp(min=0)
    m, s = d[d > 0].median(), lin.diag().mean()
    return torch.stack([lin / s] + [torch.exp(-g * d / m) for g in GAMMA])


def fit(k, tr, te, y):
    """predictions (kernels, alphas, te, parts), the mean taken out on the fitting people"""
    mu = y[tr].mean(0)
    v, q = torch.linalg.eigh(k[:, tr][:, :, tr])
    t, o = q.transpose(1, 2) @ (y[tr] - mu), k[:, te][:, :, tr] @ q
    return torch.stack([o @ (t / (v.clamp(min=0) + a)[:, :, None]) for a in ALPHA], 1) + mu


def read(x, y):
    k, y = ks(x), torch.as_tensor(y, dtype=torch.float64, device=DEV)
    p = torch.empty_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(len(y))):
        e = 0
        for a, b in KFold(3, shuffle=True, random_state=1).split(tr):
            e = e + ((fit(k, tr[a], tr[b], y) - y[tr[b]]) ** 2).sum(2)
        best, f = e.reshape(-1, y.shape[1]).argmin(0), fit(k, tr, te, y).flatten(0, 1)
        for j, b in enumerate(best):
            p[te, j] = f[b, :, j]
    return (1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).cpu().numpy()


def z(x):
    sd = x.std(0)
    x = x[:, sd > 1e-6 * sd.max()]
    return (x - x.mean(0)) / x.std(0)


def cut(x, n):
    x = torch.as_tensor(z(x), device=DEV, dtype=torch.float64)
    u, s, _ = torch.linalg.svd(x, full_matrices=False)
    return (u[:, :n] * s[:n]).cpu().numpy()


def inputs(run, trained):
    report, model, pool, residual, _ = B.load(run, DEV, trained=trained)
    a, got, hooks = report["args"], [[], []], []
    for v, net in enumerate((model.encoder, model.encoder_v1)):
        hooks.append(net.net[-1].register_forward_pre_hook(lambda m, i, v=v: got[v].append(i[0].cpu().numpy())))
    test = warm.Bank(a["bank"], "test", a["t1key"], int(a.get("test_subjects", 1000)), residual)
    code = warm.features(model, test, DEV, pool=pool)["code"]
    return code, [np.concatenate(g) for g in got], (model.encoder.net[-1], model.encoder_v1.net[-1])


out = {}
for arm, (name, stage, step) in list(ARMS.items())[6:]:
    runs = sorted(glob.glob(str(D / "runs" / f"{BASE}{name}_s*")), key=lambda r: int(r.rsplit("_s", 1)[1]))[:5]
    out[arm] = {"seeds": [], "reads": []}
    for run in runs:
        seed = int(run.rsplit("_s", 1)[1])
        f = D / "causal" / stage / "bundles" / f"{Path(run).name}{step}.npz"
        if not f.exists():
            print("no saved code for", Path(run).name, flush=True)
            continue
        b = np.load(f)
        names, own = json.loads(str(b["meta"]))["content_factor_names"], b["z_own"]
        rec = {}
        for state in ("trained", "untrained"):
            code, maps, last = inputs(run, state == "trained")
            for i in range(2):  # the caught layer times the last map's weights is the code
                w = last[i].weight.detach().cpu().numpy(), last[i].bias.detach().cpu().numpy()
                assert maps[i].shape[1] == w[0].shape[1] and np.abs(maps[i] @ w[0].T + w[1] - code[i]).max() < 1e-3 * max(1, np.abs(code[i]).max()), "the caught layer does not give the code"
            if state == "trained":
                gap = max(np.abs(code[0] - b["emb_view1"]).max() / b["emb_view1"].std(), np.abs(code[1] - b["emb_view2"]).max() / b["emb_view2"].std())
                assert gap < 1e-2, f"{run}: code differs from the saved one by {gap}"
            n = code[0].shape[1]
            sets = {"code": [z(c) for c in code], "map": [z(m) for m in maps], "map cut to code width": [cut(m, n) for m in maps]}
            for k, (p, q) in sets.items():
                scale = lambda x: x / np.sqrt((x**2).sum(1).mean())
                rec[f"{state}; {k}"] = {"T1": read(p, own).tolist(), "FLAIR": read(q, own).tolist(), "both": read(np.hstack([scale(p), scale(q)]), own).tolist()}
        out[arm]["names"] = names
        out[arm]["seeds"].append(seed)
        out[arm]["reads"].append(rec)
        json.dump(out, open(sys.argv[1], "w"))
    if not out[arm]["seeds"]:
        continue
    weak = "spot" if "spot" in out[arm]["names"] else "sulcal"
    s = out[arm]["names"].index(weak)
    print(f"\n{arm}: {len(out[arm]['seeds'])} networks; {weak}, own part, mean R2 (networks at .5 or more)", flush=True)
    for k in out[arm]["reads"][0]:
        print(f"  {k:34s}", "  ".join(f"{h} {np.mean([r[k][h][s] for r in out[arm]['reads']]):+.3f} ({sum(r[k][h][s] >= .5 for r in out[arm]['reads'])})" for h in ("T1", "FLAIR", "both")), flush=True)
print("DONE", flush=True)
