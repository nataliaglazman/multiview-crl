"""Stage 260, part L (rules and amendment A1 in causal/stage260/NOTES.md, written 18 Dec before this code or any part L
result): one run's layers for every subject, by the export's own path (the run loaded as its export loads it, the pool
recalibrated on the bank's clean training images, eval mode), checked against the run's export (gate E), each layer cut
to its top 100 principal components (columns standardized and components fitted on the training subjects, each view
separately, as seed_stability.reduce), and written in the export format for stage 187's reader.

  python layers260.py C RUN EXPORT OUT_DIR SEED   # c512 (stage 150): PYTHONPATH=<stage260>:<stage90>:<root>:shim:.
  python layers260.py E RUN EXPORT OUT_DIR SEED   # E512 (stage 251): PYTHONPATH=<stage260>:<stage228>:<stage90>:<root>:shim:.

c512 loads through code_audit.load_run with the root's warm.py, as stage 150 exported it; E512 through stage 228's
export228.load. Writes OUT_DIR/{Cmap100,Cpool100,Chidden100,Ccode100,Cfull}_sSEED.npz (E: Emap100, Ecode100, Efull)
and OUT_DIR/{C,E}_sSEED.json (gate E and the variance each cut keeps; aggregates only). Refuses if any output exists.
"""

import argparse
import json
from pathlib import Path

import numpy as np

K = 100  # C's hidden width, and the largest rank c512's code can have
LAYERS = {"C": ("map", "pool", "hidden", "code"), "E": ("map", "code")}
GATE_CORR, GATE_RMS = 0.999, 0.01  # amendment A1
SPLITS = ("train", "val", "test")
GRID = 6  # C's map is averaged to the 6^3 grid of E's map


def outputs(kind, out_dir, seed):
    names = [f"{kind}{layer}{K}" for layer in LAYERS[kind]] + [f"{kind}full"]
    return [Path(out_dir) / f"{n}_s{seed}.npz" for n in names] + [Path(out_dir) / f"{kind}_s{seed}.json"]


def reduce(rows, n_train, k=K):
    """rows (2, n, d): each view's top k principal components for every row (seed_stability.reduce: columns
    standardized and components fitted on the first n_train rows), and the share of those rows' variance they keep."""
    out, kept = [], []
    for v in range(rows.shape[0]):
        fit = rows[v][:n_train].astype(np.float64)
        mean, sd = fit.mean(0), fit.std(0) + 1e-12
        z_fit, z_all = (fit - mean) / sd, (rows[v].astype(np.float64) - mean) / sd
        _, s, vt = np.linalg.svd(z_fit, full_matrices=False)
        out.append(z_all @ vt[:k].T)
        kept.append(float((s[:k] ** 2).sum() / (s**2).sum()))
    return np.stack(out), kept


def gate_e(recomputed, export):
    """Per view: over the units that vary in the export, the smallest correlation over subjects between the recomputed
    code and the export, and the largest root mean square difference over the export's SD (amendment A1)."""
    views = []
    for v in range(2):
        a, b = recomputed[v].astype(np.float64), export[v].astype(np.float64)
        sd = b.std(0)
        ok = sd > 1e-12
        ac, bc = a - a.mean(0), b - b.mean(0)
        corr = (ac * bc).sum(0) / np.sqrt((ac**2).sum(0) * (bc**2).sum(0) + 1e-300)
        rms = np.sqrt(((a - b) ** 2).mean(0)) / np.where(ok, sd, 1.0)
        views.append({"units": int(ok.sum()), "constant_units": int((~ok).sum()),
                      "constant_recomputed_spread": float(a[:, ~ok].std(0).max()) if (~ok).any() else 0.0,
                      "min_corr": float(corr[ok].min()), "max_rms_over_sd": float(rms[ok].max()),
                      "median_rms_over_sd": float(np.median(rms[ok])), "max_abs": float(np.abs(a - b).max())})
    passes = all(r["min_corr"] >= GATE_CORR and r["max_rms_over_sd"] <= GATE_RMS
                 and r["constant_recomputed_spread"] <= 1e-6 for r in views)
    return {"passes": bool(passes), "views": views}


def layers_of(kind, model, pool, bank, device, batch=32, grid=GRID):
    """{layer: (2, n, d)} for one split, as warm.features computes the code (eval mode), with the layers before it:
    C: the backbone map averaged to 6^3, TailCode's gauged pooled vector, the head's hidden units, the code; E: the
    encoder's input to its linear map (captured by a hook on each view's encoder), the code."""
    import torch
    import torch.nn.functional as F

    names = LAYERS[kind]
    rows = {n: [[], []] for n in names}
    captured, hooks = {}, []
    if kind == "E":
        for view, enc in enumerate((model.encoder, model.encoder_v1)):
            hooks.append(enc.net[-1].register_forward_hook(
                lambda module, inp, out, view=view: captured.__setitem__(view, inp[0].detach())))
    states = [(m, m.training) for m in (model, pool)]
    model.eval()
    pool.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(bank), batch):
                x = bank.images(np.arange(start, min(start + batch, len(bank))), device)
                h = model._encode(x, 2, None)
                parts = pool.pooled(h)
                if kind == "C":
                    if any(s % grid for s in h.shape[2:]):
                        raise SystemExit(f"the backbone map {tuple(h.shape[2:])} does not average to {grid}^3 blocks")
                    maps = F.adaptive_avg_pool3d(h, grid).flatten(1).chunk(2)
                for view, p in enumerate(parts):
                    rows["code"][view].append(pool.head(p)[:, : pool.units].cpu().numpy())
                    if kind == "C":
                        rows["map"][view].append(maps[view].cpu().numpy())
                        rows["pool"][view].append(p.cpu().numpy())
                        rows["hidden"][view].append(pool.head[1](pool.head[0](p)).cpu().numpy())
                    else:
                        rows["map"][view].append(captured.pop(view).flatten(1).cpu().numpy())
    finally:
        for hook in hooks:
            hook.remove()
        for m, flag in states:
            m.train(flag)
    return {n: np.stack([np.concatenate(rows[n][v]) for v in range(2)]).astype(np.float32) for n in names}


def load(kind, run, device):
    """(report, model, pool, residual, step) as the run's export loaded it."""
    import code_audit
    import warm

    if kind == "E":
        import export228

        if not warm.__file__.endswith("/stage228/warm.py") or code_audit.warm is not warm:
            raise SystemExit(f"E512 needs stage 228's warm.py, got {warm.__file__}")
        return export228.load(run, device, trained=True)
    if Path(warm.__file__).parent.name.startswith("stage"):
        raise SystemExit(f"c512 loads with the root's warm.py, as stage 150 exported it, got {warm.__file__}")
    return code_audit.load_run(Path(run), device, trained=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=sorted(LAYERS))
    p.add_argument("run")
    p.add_argument("export")
    p.add_argument("out_dir")
    p.add_argument("seed", type=int)
    p.add_argument("--grid", type=int, default=GRID, help="C's map averaged to grid^3 (6 on the 96^3 bank; the stand-in check uses 4)")
    a = p.parse_args()
    import warm

    out_dir = Path(a.out_dir)
    targets = outputs(a.kind, out_dir, a.seed)
    if any(t.exists() for t in targets):
        raise SystemExit(f"refused: an output exists ({[t.name for t in targets if t.exists()]})")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = warm.pick_device()
    report, model, pool, residual, step = load(a.kind, a.run, device)
    args = report["args"]
    banks = {s: warm.Bank(args["bank"], s, args["t1key"], None, residual, real=True) for s in SPLITS}
    pool = warm.recalibrated_pool(model, pool, banks["train"], device)
    per_split = {s: layers_of(a.kind, model, pool, banks[s], device, grid=a.grid) for s in SPLITS}
    ids = {s: np.asarray(np.load(f"{args['bank']}/{s}_ids.npy", allow_pickle=True)).astype(str) for s in SPLITS}
    with np.load(a.export) as e:
        for s in SPLITS:
            if not np.array_equal(e[f"ids_{s}"].astype(str), ids[s]):
                raise SystemExit(f"{s}: the export's subjects differ from the bank's")
        export = np.concatenate([e[f"code_{s}"] for s in SPLITS], axis=1)
    sizes = [len(ids[s]) for s in SPLITS]
    n_train = sizes[0]
    whole = {layer: np.concatenate([per_split[s][layer] for s in SPLITS], axis=1) for layer in LAYERS[a.kind]}
    gate = gate_e(whole["code"], export)
    info = {"kind": a.kind, "run": Path(a.run).name, "step": int(step), "device": str(device), "grid": a.grid,
            "subjects": dict(zip(SPLITS, sizes)), "widths": {k: int(v.shape[2]) for k, v in whole.items()},
            "gate_e": gate, "kept": {}}
    print("GATE E", "passes" if gate["passes"] else "FAILS", json.dumps(gate["views"]), flush=True)

    def write(name, rows):
        parts = np.split(rows, np.cumsum(sizes)[:-1], axis=1)
        np.savez(out_dir / f"{name}_s{a.seed}.npz", **{f"code_{s}": part.astype(np.float32) for s, part in zip(SPLITS, parts)},
                 **{f"ids_{s}": ids[s] for s in SPLITS},
                 meta=json.dumps({"run": Path(a.run).name, "layer": name, "step": int(step)}))

    for layer, rows in whole.items():
        reduced, kept = reduce(rows, n_train)
        info["kept"][layer] = kept
        write(f"{a.kind}{layer}{K}", reduced)
        print(f"{a.kind}{layer}{K}: width {rows.shape[2]} -> {K}, variance kept {kept[0]:.3f} / {kept[1]:.3f}", flush=True)
    write(f"{a.kind}full", whole["code"])
    (out_dir / f"{a.kind}_s{a.seed}.json").write_text(json.dumps(info, indent=1))
    print("LAYERS DONE", a.kind, a.seed, flush=True)


if __name__ == "__main__":
    main()
