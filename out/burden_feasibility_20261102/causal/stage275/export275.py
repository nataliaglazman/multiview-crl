"""Stage 275's exports (rules: causal/stage275/NOTES.md): each run's blocks for the 2,000 training and 1,000 test
subjects, with this stage's trainer (parcel_warm.py: setup, build, codes, open_bank honouring the run's recorded
--no-residual), in stage 271's codes_s{seed}.npz format; --untrained gives the same model before training (calibrated
pools, as the trainer's own export does). Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python export275.py OUT_DIR [--seeds 166 ...] [--runs-dir DIR] [--untrained]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARCELS = HERE.parent / "stage151" / "parcels.npz"
PREFIX = "ssl_geo16pb_untied_nores_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100"
SEEDS = (166, 167, 168, 169, 170)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def export(out_dir, seeds, runs_dir, untrained=False, prefix=PREFIX):
    import torch

    sys.path.insert(0, str(HERE))
    import parcel_warm as PW

    warm = PW.C.load_warm()
    device = warm.pick_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        run = Path(runs_dir) / f"{prefix}_s{seed}"
        report = json.loads((run / "report.json").read_text())
        if not report.get("no_residual"):
            raise SystemExit(f"{run} was not trained with --no-residual")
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
        if untrained:
            PW.calibrate(model, pools, PW.open_bank(warm, a.bank, "train", t1key, no_residual=True), device, names,
                         masks_t, box)
            step = 0
        else:
            state = torch.load(run / "model.pt", map_location=device)
            model.load_state_dict(state["model"])
            pools.load_state_dict(state["pools"])
            step = int(state["step"])
        arrays = {}
        for split, n in (("train", None), ("test", int(r.get("test_subjects", 1000)))):
            bank = PW.open_bank(warm, a.bank, split, t1key, n, no_residual=True)
            code = PW.codes(model, pools, bank, device, names, masks_t, box, units)
            arrays[f"{split}_t1"], arrays[f"{split}_flair"] = (np.asarray(c, np.float32) for c in code)
            arrays[f"{split}_zc"] = np.asarray(bank.zc, np.float32)
        meta = {"source_run": str(run), "step": step, "untrained": untrained, "no_residual": True,
                "blocks": {c: [i * units, (i + 1) * units] for i, c in enumerate(names)}, "parcels": names,
                "parcel_warm_sha": sha(HERE / "parcel_warm.py"), "masks_sha256": report["masks_sha256"]}
        tag = "untrained_" if untrained else ""
        np.savez_compressed(out_dir / f"codes_{tag}s{seed}.npz", **arrays, meta=json.dumps(meta, indent=1))
        print(f"seed {seed}: step {step}, train {arrays['train_t1'].shape}, test {arrays['test_t1'].shape}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--runs-dir", default="out/burden_feasibility_20261102/runs")
    p.add_argument("--untrained", action="store_true")
    p.add_argument("--prefix", default=PREFIX)
    a = p.parse_args()
    export(a.out, a.seeds, a.runs_dir, a.untrained, a.prefix)


if __name__ == "__main__":
    main()
