"""Stage 271's inputs (rules: causal/stage271/NOTES.md). No labels are used to make them.

  codes       each stage 171 untied run's blocks (40,000 steps, model.pt) for the 2,000 training subjects and the 1,000
              test subjects, with stage 171's trainer unchanged (parcel_warm.py: build, setup, codes). Gate E: the test
              codes equal stage 171's exports (untied_s{seed}_trained.npz) to 1e-4.
  components  each geometric parcel's scan voxels (no residual channel) per view, projected on the training subjects'
              64 principal components (crop_gate.crop_features, stage 151's step A features), for both splits. Gate F:
              the test components equal stage 151's features.npz to 1e-6.

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.

    python export271.py codes OUT_DIR [--seeds 166 ... 170]
    python export271.py components OUT_NPZ
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE171 = HERE.parent / "stage171"
STAGE151 = HERE.parent / "stage151"
PARCELS = STAGE151 / "parcels.npz"
PREFIX = "ssl_geo16pb_untied_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100"
SEEDS = (166, 167, 168, 169, 170)
TOL_CODES, TOL_COMPONENTS = 1e-4, 1e-6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def export_codes(out_dir, seeds, runs_dir):
    import torch

    sys.path.insert(0, str(STAGE171))
    import parcel_warm as PW

    warm = PW.C.load_warm()
    device = warm.pick_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = {}
    for seed in seeds:
        run = Path(runs_dir) / f"{PREFIX}_s{seed}"
        report = json.loads((run / "report.json").read_text())
        r = report["args"]
        a = argparse.Namespace(bank=r["bank"], parcels=str(PARCELS), key=r["key"], jitter=float(r["jitter"]),
                               rotate=float(r["rotate"]))
        t1key, units = r["t1key"], int(report["units"])
        names, masks, margin = PW.setup(a)
        if names != report["parcels"] or margin != report["margin"] or PW.masks_sha256(a.parcels) != report["masks_sha256"]:
            raise SystemExit("the parcels differ from the run's")
        _, model, pools, box = PW.build(warm, int(r["seed"]), units, t1key, a.bank, device, names, masks, margin,
                                        bool(report.get("untied")))
        if {c: [list(x) for x in box[c]] for c in names} != report["boxes"]:
            raise SystemExit("the parcels' boxes differ from the run's")
        masks_t = PW.mask_tensors(names, masks, device)
        state = torch.load(run / "model.pt", map_location=device)
        model.load_state_dict(state["model"])
        pools.load_state_dict(state["pools"])
        arrays = {}
        for split, n in (("train", None), ("test", int(r.get("test_subjects", 1000)))):
            bank = warm.Bank(a.bank, split, t1key, n, True)
            code = PW.codes(model, pools, bank, device, names, masks_t, box, units)
            arrays[f"{split}_t1"], arrays[f"{split}_flair"] = (np.asarray(c, np.float32) for c in code)
            arrays[f"{split}_zc"] = np.asarray(bank.zc, np.float32)
        ref = np.load(STAGE171 / "exports" / f"untied_s{seed}_trained.npz", allow_pickle=True)
        diff = max(float(np.abs(arrays["test_t1"] - ref["emb_view1"]).max()),
                   float(np.abs(arrays["test_flair"] - ref["emb_view2"]).max()))
        gate[seed] = diff
        meta = {"source_run": str(run), "step": int(state["step"]), "blocks": {c: [i * units, (i + 1) * units]
                for i, c in enumerate(names)}, "parcels": names, "parcel_warm_sha": sha(STAGE171 / "parcel_warm.py"),
                "masks_sha256": report["masks_sha256"], "gate_e_max_diff": diff}
        np.savez_compressed(out_dir / f"codes_s{seed}.npz", **arrays, meta=json.dumps(meta, indent=1))
        print(f"seed {seed}: step {state['step']}, train {arrays['train_t1'].shape}, test {arrays['test_t1'].shape}, "
              f"gate E max diff {diff:.2e}", flush=True)
    ok = all(v <= TOL_CODES for v in gate.values())
    (out_dir / "gate_e.json").write_text(json.dumps({"max_diff": gate, "tolerance": TOL_CODES, "passes": ok}, indent=1))
    print("gate E", "passes" if ok else "FAILS", gate)
    return ok


def export_components(out):
    sys.path.insert(0, str(HERE.parent / "stage137"))
    import crop_gate as G

    lab = np.load(PARCELS)["geometric"]
    names = [f"g{i:02d}" for i in range(16)]
    ref = np.load(STAGE151 / "geometric" / "features.npz")
    arrays, gate = {}, {}
    for view, key in G.VIEWS.items():
        # crop_gate.crop_features' lines, with each split's volumes read once for all 16 parcels
        train_all = np.asarray(np.load(G.BANK / f"train_{key}.npy", mmap_mode="r"), np.float32)
        test_all = np.asarray(np.load(G.BANK / f"test_{key}.npy", mmap_mode="r"), np.float32)
        for c in names:
            mask = lab == int(c[1:])
            xt = np.asarray(train_all[:, mask], np.float32)
            mean = xt.mean(0)
            xt -= mean
            gram = xt @ xt.T
            vals, vecs = np.linalg.eigh(gram.astype(np.float64))
            order = np.argsort(vals)[::-1][:G.COMPONENTS]
            basis = (xt.T @ vecs[:, order]) / np.sqrt(np.maximum(vals[order], 1e-12))
            for split, held_all in (("train", train_all), ("test", test_all)):
                xh = np.asarray(held_all[:, mask], np.float32) - mean
                arrays[f"{split}_{view}_{c}"] = (xh @ basis).astype(np.float64)
            k = f"{c}_{view}" if f"{c}_{view}" in ref.files else None
            gate[f"{view}_{c}"] = None if k is None else float(np.abs(arrays[f"test_{view}_{c}"] - ref[k]).max())
            print(view, c, "gate F", gate[f"{view}_{c}"], flush=True)
    meta = {"parcels_sha": sha(PARCELS), "crop_gate_sha": sha(HERE.parent / "stage137" / "crop_gate.py"),
            "reference_keys": ref.files[:4], "gate_f": gate}
    np.savez_compressed(out, **arrays, meta=json.dumps(meta, indent=1))
    ok = all(v is not None and v <= TOL_COMPONENTS for v in gate.values())
    print("gate F", "passes" if ok else "FAILS (or reference keys not matched)")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("codes", "components"))
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--runs-dir", default="out/burden_feasibility_20261102/runs")
    a = p.parse_args()
    ok = export_codes(a.out, a.seeds, a.runs_dir) if a.what == "codes" else export_components(a.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
