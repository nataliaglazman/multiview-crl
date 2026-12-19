"""Stage 262's export (rules in causal/stage262/NOTES.md, written 18 Dec 12:34 before this code or any result): one
E512 seed's code (stage 251's run, loaded by stage 228's export228.load, the gauge recalibrated on the bank's clean
training images: stage90/adni_width.py's export path) for every row of the bank (1,552) and of stage 246's extra bank
(1,565), both views. Gate X: the bank's recomputed codes against the run's stage 251 export, per view and unit
(correlation at least .999, RMS difference at most .01 of the unit's SD; stage 260's amendment A1, its gate copied).

  python export262.py OUT.npz RUN EXPORT EXTRA_BANK

Writes OUT.npz (per-person codes and IDs: on the cluster only) and OUT.json (gate X and counts: aggregates). Refuses
if either exists. Run with stage228 first on PYTHONPATH (warm and export228 are its copies), then stage90 and the root.
"""

import json
import sys
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
GATE_CORR, GATE_RMS = 0.999, 0.01


def gate_x(recomputed, export):
    """stage260/layers260.py's gate_e, copied: per view, over the units that vary in the export, the smallest
    correlation over subjects between the recomputed code and the export, and the largest root mean square difference
    over the export's SD."""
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


def main():
    out, run, export_path, extra_dir = (Path(x) for x in sys.argv[1:5])
    info_path = out.with_suffix(".json")
    if out.exists() or info_path.exists():
        raise SystemExit(f"refused: {out.name} or {info_path.name} exists")
    import code_audit
    import export228
    import warm

    if not warm.__file__.endswith("/stage228/warm.py") or code_audit.warm is not warm:
        raise SystemExit(f"E512 needs stage 228's warm.py, got {warm.__file__}")
    device = warm.pick_device()
    report, model, pool, residual, step = export228.load(run, device, trained=True)
    if pool is None:
        raise SystemExit(f"{run.name}: the code must come from the run's head")
    a = report["args"]
    banks = {s: warm.Bank(a["bank"], s, a["t1key"], None, residual, real=True) for s in SPLITS}
    pool = warm.recalibrated_pool(model, pool, banks["train"], device)
    arrays = {f"code_{s}": np.stack(warm.features(model, banks[s], device, pool=pool)["code"]).astype(np.float32)
              for s in SPLITS}
    extra = warm.Bank(str(extra_dir), "train", a["t1key"], None, residual, real=True)
    arrays["code_extra"] = np.stack(warm.features(model, extra, device, pool=pool)["code"]).astype(np.float32)
    for s in SPLITS:
        arrays[f"ids_{s}"] = np.asarray(np.load(f"{a['bank']}/{s}_ids.npy", allow_pickle=True)).astype(str)
        if len(arrays[f"ids_{s}"]) != arrays[f"code_{s}"].shape[1]:
            raise SystemExit(f"{s}: {arrays[f'code_{s}'].shape[1]} codes for {len(arrays[f'ids_{s}'])} IDs")
    n_extra = len(np.load(extra_dir / "train_ids.npy", allow_pickle=True))
    if arrays["code_extra"].shape[1] != n_extra:
        raise SystemExit(f"{extra_dir}: {arrays['code_extra'].shape[1]} codes for {n_extra} rows")
    with np.load(export_path) as e:
        for s in SPLITS:
            if not np.array_equal(e[f"ids_{s}"].astype(str), arrays[f"ids_{s}"]):
                raise SystemExit(f"{s}: the export's subjects differ from the bank's")
        exported = np.concatenate([e[f"code_{s}"] for s in SPLITS], axis=1)
    gate = gate_x(np.concatenate([arrays[f"code_{s}"] for s in SPLITS], axis=1), exported)
    meta = {"run": run.name, "step": int(step), "device": str(device), "extra_dir": str(extra_dir),
            "rows": {**{s: int(arrays[f"code_{s}"].shape[1]) for s in SPLITS}, "extra": int(n_extra)},
            "units": int(arrays["code_train"].shape[2])}
    np.savez(out, **arrays, meta=json.dumps(meta))
    info_path.write_text(json.dumps({**meta, "gate_x": gate}, indent=1))
    worst = (min(r["min_corr"] for r in gate["views"]), max(r["max_rms_over_sd"] for r in gate["views"]))
    print(f"GATE X {'passes' if gate['passes'] else 'FAILS'}: smallest correlation {worst[0]:.6f}, largest RMS / SD "
          f"{worst[1]:.5f}", flush=True)
    print(f"EXPORT DONE {out.name}: {meta['rows']} rows, {meta['units']} units, step {step}, {device}", flush=True)


if __name__ == "__main__":
    main()
