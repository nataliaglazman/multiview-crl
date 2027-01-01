"""Rules: NOTES.md.   python inside385.py read OUT KIND SEED | result OUT      (from the repository root)"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("out/burden_feasibility_20261102")
sys.path[:0] = [str(ROOT), *(str(ROOT / "causal" / f"stage{n}") for n in (384, 260, 251, 187, 208, 90)), "out/regional_pilot_20261028/shim", "."]
NEW, MAIN, CODES = ROOT / "bank_causal_nofield_fixedpos_s385new", ROOT / "bank_causal_nofield_fixedpos", ROOT / "causal/stage385/codes"
RUNS = {"contrastive": "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100_s{}", "autoencoder": "ssl_ae_recon_jit2rot3_restail_t104_causal_nofield_fixedpos_c10_20k_a100_s{}"}
KINDS, SEEDS, LAYERS, HOWS, BURDEN = ("contrastive", "autoencoder", "untrained"), range(66, 71), ("code", "last", "boxes"), ("both", "T1", "FLAIR"), 2
FLAT, FAR, LONG, SHORT = 1e-6, 20.0, 2048, 512   # read384's


def folds(n=1000):
    parts = np.array_split(np.random.default_rng(385).permutation(n), 5)
    return [(np.setdiff1d(np.arange(n), h), h) for h in parts]


def products(x, long):
    """read406.products for one scan, in pieces: (5, n, n) and the columns counted."""
    k, wide, kept = np.zeros((5, len(x), len(x))), np.zeros(5), []
    for f, (fit, _) in enumerate(folds(len(x))):
        for i in range(0, x.shape[1], 16384):
            z = x[:, i:i + 16384].astype(np.float64)
            if long:
                sd = z[fit].std(0)
                on = sd > FLAT
                z = np.clip((z[:, on] - z[fit][:, on].mean(0)) / sd[on], -FAR, FAR)
            z = (z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12)
            if long:
                z = np.clip(z, -FAR, FAR)
            k[f] += z @ z.T
            wide[f] += z.shape[1]
        kept.append(int(wide[f]))
        if wide[f] > LONG:
            k[f] *= SHORT / wide[f]
            wide[f] = SHORT
    return k, wide, kept


def predictions(k, wide, y):
    import read384 as Q
    import score260

    grid, out = score260.GRIDS["wide"], np.zeros(y.shape)
    for f, (fit, new) in enumerate(folds(len(y))):
        out[new] = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, new, grid), y[fit], grid["ridge"])[0]
    return out


def read(out, kind, seed):
    import causal_bundle
    import code_audit
    import torch
    import torch.nn.functional as F
    import warm

    done = out / f"{kind}_s{seed}.npz"
    if done.exists():
        return
    t0, run = time.time(), ROOT / "runs" / RUNS["contrastive" if kind == "untrained" else kind].format(seed)
    rep, model, pool, residual, step = code_audit.load_run(run, "cpu", trained=kind != "untrained")
    assert residual and rep["args"]["seed"] == str(seed) and rep["args"]["content_units"] == "10" and step == (0 if kind == "untrained" else 20000)
    if kind == "untrained":
        causal_bundle.calibrate(model, pool, warm.Bank(str(MAIN), "train", "t1_04", residual=True), "cpu", subjects=320)
    bank, box = warm.Bank(str(NEW), "test", "t1_04", 1000, True), []
    for enc in (model.encoder, model.encoder_v1):
        enc.layers[3].register_forward_hook(lambda m, i, o: box.append(F.avg_pool3d(o, (2, 2, 4)).flatten(1).numpy().copy()))
    n = len(bank)
    got = {"code": np.empty((2, n, 10), np.float32), "last": np.empty((2, n, 64 * 16**3), np.float32), "boxes": np.empty((2, n, 64 * 256), np.float32)}
    with torch.no_grad():
        for i in range(0, n, 32):
            box.clear()
            h = model._encode(bank.images(np.arange(i, min(i + 32, n)), "cpu"), 2, None)
            for v, (part, p) in enumerate(zip(h.chunk(2), pool.pooled(h))):
                at = slice(i, i + len(part))
                got["code"][v, at], got["last"][v, at], got["boxes"][v, at] = pool.head(p)[:, :10].numpy(), part.flatten(1).numpy(), box[v]
    t1 = time.time()
    assert all(np.isfinite(x).all() for x in got.values())
    with np.load(CODES / f"contrastive_s{seed}.npz") as d:
        own, names = d["z_own"].astype(float), json.loads(str(d["meta"]))["content_factor_names"]
    assert names[BURDEN] == "burden" and own.shape == (n, 7)   # the order of people is checked by the codes below
    gap = None
    if kind != "untrained":
        with np.load(CODES / f"{'contrastive' if kind == 'contrastive' else 'AE-shift'}_s{seed}.npz") as d:
            gap = max(float(np.abs(got["code"][v] - d[k]).max() / d[k].std()) for v, k in enumerate(("emb_view1", "emb_view2")))
        if not gap < 1e-2:
            raise SystemExit(f"A CHECK FAILS: {kind} {seed} gives its saved code only within {gap}")
    y, keep, wides = (own - own.mean(0)) / own.std(0), {}, {}
    for layer in LAYERS:
        x = got.pop(layer)
        k = [products(x[v], layer != "code") for v in range(2)]
        del x
        wides[layer] = [k[0][2], k[1][2]]
        for how, vs in (("both", (0, 1)), ("T1", (0,)), ("FLAIR", (1,))):
            keep[f"{layer}|{how}"] = predictions(sum(k[v][0] for v in vs), sum(k[v][1] for v in vs), y)
        del k
    note = {"code gap to stage 385, in code SDs": gap, "columns kept, by scan and fold": wides, "seconds to run the network": t1 - t0, "seconds in all": time.time() - t0, "model.pt": hashlib.sha256((run / "model.pt").read_bytes()).hexdigest()[:12] if kind != "untrained" else "seed's own start"}
    np.savez(done.with_name(f".{done.name}"), y=y, names=names, note=json.dumps(note), **keep)
    done.with_name(f".{done.name}").rename(done)
    r = {key: 1 - ((y - p)**2).mean(0) for key, p in keep.items()}
    print(kind, seed, "seconds", round(t1 - t0), round(time.time() - t0), "code gap", gap, "burden in the code, T1 / FLAIR", *(round(float(r[f"code|{h}"][BURDEN]), 3) for h in ("T1", "FLAIR")), flush=True)


def result(out):
    got = {(k, s): dict(np.load(out / f"{k}_s{s}.npz")) for k in KINDS for s in SEEDS}
    y, names = got["contrastive", 66]["y"], [str(x) for x in got["contrastive", 66]["names"]]
    assert all(np.array_equal(d["y"], y) for d in got.values())
    n = len(y)
    w = np.vstack([np.ones(n), np.random.default_rng(385).multinomial(n, np.ones(n) / n, 2000)]).astype(float)
    spread = w @ y**2 - (w @ y)**2 / w.sum(1)[:, None]
    r2 = {(k, s, c): 1 - (w @ (y - d[c])**2) / spread for (k, s), d in got.items() for c in (f"{l}|{h}" for l in LAYERS for h in HOWS)}   # (1 + 2,000, 7)
    of = {"seven": lambda x: x.mean(1), "burden": lambda x: x[:, BURDEN], **{f: (lambda x, j=j: x[:, j]) for j, f in enumerate(names)}}
    burden = {k: [float(np.mean([r2[k, s, f"code|{h}"][0, BURDEN] for s in SEEDS])) for h in ("T1", "FLAIR")] for k in KINDS}
    ok = all(abs(v - .68) <= .05 for v in burden["contrastive"]) and all(abs(v) <= .05 for v in burden["autoencoder"])
    out_, lines = {"check on the codes, burden T1 / FLAIR": burden, "check passes": bool(ok), "names": names, "table": {}, "gaps": {}}, []
    for h in HOWS:
        lines += ["", f"{h}: layer | measure | contrastive | autoencoder | untrained | gap [95%] | pairs ahead | each pair"]
        for l in LAYERS:
            for m, f in of.items():
                a = {k: np.stack([f(r2[k, s, f"{l}|{h}"]) for s in SEEDS]) for k in KINDS}
                d = a["contrastive"] - a["autoencoder"]
                t = out_["table"][f"{h}|{l}|{m}"] = {k: v[:, 0].tolist() for k, v in a.items()}
                g = out_["gaps"][f"{h}|{l}|{m}"] = {"gap": float(d[:, 0].mean()), "interval": [float(q) for q in np.percentile(d.mean(0)[1:], [2.5, 97.5])], "ahead": int((d[:, 0] > 0).sum())}
                for k in KINDS[:2]:
                    e = (a[k] - a["untrained"]).mean(0)
                    g[f"{k} - untrained"] = [float(e[0]), *(float(q) for q in np.percentile(e[1:], [2.5, 97.5]))]
                lines.append(f"{l} | {m} | " + " | ".join(f"{np.mean(t[k]):.3f}" for k in KINDS) + f" | {g['gap']:+.3f} [{g['interval'][0]:+.3f}, {g['interval'][1]:+.3f}] | {g['ahead']} of 5 | " + " ".join(f"{q:+.3f}" for q in d[:, 0]))
    g = out_["gaps"]["both|boxes|seven"]
    lo, hi = g["interval"]
    word = "NO VERDICT: the codes do not give stage 385's numbers" if not ok else "LEADS INSIDE, TRUTH KNOWN" if g["gap"] >= .03 and lo > 0 and g["ahead"] >= 4 and g["contrastive - untrained"][0] >= 0 else "NO LEAD INSIDE" if hi < .03 else "can't tell"
    out_["word"], out_["notes"] = word, {f"{k} {s}": json.loads(str(got[k, s]["note"])) for k, s in got}
    text = "\n".join([f"WORD: {word}", f"check on the codes, burden T1 / FLAIR: {burden}", f"rule row: {g}", *lines])
    (out / "result.json").write_text(json.dumps(out_, indent=1))
    (out / "result.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    read(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])) if sys.argv[1] == "read" else result(Path(sys.argv[2]))
