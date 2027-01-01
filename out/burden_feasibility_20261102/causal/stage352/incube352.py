"""Stage 352, the training check of part 1 (rules: NOTES.md): the error inside the cube on the 400 validation people, unmoved scans.

    python .../stage352/incube352.py yardstick                    # the average training scan and 8 principal components a view; bank data only
    python .../stage352/incube352.py run RUN_FOLDER OUT.json      # one run: every kept checkpoint
    python .../stage352/incube352.py check OUT.json...            # the rule over the ten runs

From the repo root, with causal/stage301, the stage root, the shim and the repo root on PYTHONPATH.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
BANK = D / "bank_causal_nofield_fixedpos_s302a_cube_s352"
BOX = (slice(27, 44), slice(30, 47), slice(30, 47))
VIEWS, UNITS = ("t1_04", "flair"), 8
SHARE, FALL, NEED, LATE, END = 0.90, 0.05, 8, 14000, 20000
YARD = HERE / "gates" / "yardstick.json"


def cube(split, view, bank=BANK):
    x = np.load(bank / f"{split}_{view}.npy", mmap_mode="r")
    return np.asarray(x[(slice(None), *BOX)], dtype=np.float64).reshape(len(x), -1)


def yardstick(bank=BANK):
    """Per view: mean squared error on the validation people of the average training scan, and of the best 8 linear numbers."""
    out = {}
    for view in VIEWS:
        train, val = cube("train", view, bank), cube("val", view, bank)
        mean = train.mean(0)
        axes = np.linalg.eigh(np.cov((train - mean).T))[1][:, ::-1][:, :UNITS]
        rest = (val - mean) - (val - mean) @ axes @ axes.T
        out[view] = {"mean scan": float(((val - mean) ** 2).mean()), "8 components": float((rest**2).mean())}
    out["people"], out["voxels"] = [len(train), len(val)], train.shape[1]
    for k in ("mean scan", "8 components"):
        out[k] = float(np.mean([out[v][k] for v in VIEWS]))
    return out


def one(run, out, bank=BANK):
    import torch
    import warm

    run = Path(run)
    report = json.loads((run / "report.json").read_text())
    a = report["args"]
    if a["recon_only"] != "True" or Path(a["bank"]).name != bank.name:
        raise SystemExit(f"{run} is not an autoencoder on the cube")
    units, device = int(a["content_units"]), warm.pick_device()
    test = warm.Bank(a["bank"], "val", a["t1key"], None)
    errors = {}
    for path in sorted(run.glob("model_*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        torch.manual_seed(int(a["seed"]))
        model = warm.T.build_encoder(warm.run_args())
        pool = warm.ae_arm(model, int(a["seed"]), 1, 64, units)
        model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])
        recon = torch.nn.ModuleList(warm.ReconDecoder(units, 64) for _ in range(2))
        recon.load_state_dict(state["recon"]["decoders"])
        for m in (model, pool, recon):
            m.to(device).eval()
        total = np.zeros(2)
        with torch.no_grad():
            for i in range(0, len(test), 50):
                x = test.images(np.arange(i, min(i + 50, len(test))), device)
                b = len(x) // 2
                code = pool(model._encode(x, 2, None))[:, :units]
                for v in range(2):
                    gap = (recon[v](code[v * b : (v + 1) * b]) - x[v * b : (v + 1) * b])[(slice(None), 0, *BOX)]
                    total[v] += float(gap.double().square().sum())
        errors[int(state["step"])] = [float(t) for t in total / (len(test) * 17**3)]
    Path(out).write_text(json.dumps({"run": run.name, "seed": int(a["seed"]), "error": errors, "whole loss": {r["step"]: r["heldout_recon"] for r in report["history"]}}, indent=1))
    print(run.name, {k: round(float(np.mean(v)), 5) for k, v in errors.items()}, flush=True)


def judge(rows, yard):
    """The rule: one row of numbers a run, and whether 8 or more pass both parts."""
    out, best = [], yard["mean scan"] - yard["8 components"]
    for r in rows:
        e = {int(k): float(np.mean(v)) for k, v in r["error"].items()}
        share, fall = (yard["mean scan"] - e[END]) / best, 1 - e[END] / e[LATE]
        out.append({"seed": r["seed"], "error": e[END], "share": share, "fall": fall, "passes": bool(share >= SHARE and fall < FALL)})
    good = sum(x["passes"] for x in out)
    return {"runs": out, "good": good, "passes": good >= NEED and len(out) == 10}


def main():
    what, *a = sys.argv[1:]
    if what == "yardstick":
        got = yardstick()
        YARD.write_text(json.dumps(got, indent=1))
        print("YARDSTICK", json.dumps(got))
    elif what == "run":
        one(*a)
    elif what == "check":
        got = judge([json.loads(Path(f).read_text()) for f in a], json.loads(YARD.read_text()))
        for r in got["runs"]:
            print(f"seed {r['seed']}: error {r['error']:.5f}, {r['share']:.2f} of the 8 components' gain, falls {r['fall']:+.1%} from step {LATE}: {'passes' if r['passes'] else 'fails'}")
        print(f"TRAINING CHECK {'PASSES' if got['passes'] else 'FAILS'}: {got['good']} of {len(got['runs'])} runs")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
