"""Run the original trainer and branch all three ways on a small scan-only stand-in."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEPTH = HERE.parents[1]
ROOT = HERE.parents[3]


def invoke(trainer, args, log):
    env = dict(os.environ, PYTHONPATH=":".join(map(str, (
        trainer.parent, DEPTH, ROOT / "out/regional_pilot_20261028/shim", ROOT
    ))), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    proc = subprocess.run([sys.executable, str(trainer), *map(str, args)], cwd=ROOT, env=env,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write_text(proc.stdout)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-6000:])


def main():
    with tempfile.TemporaryDirectory(prefix="stage280-") as tmp:
        tmp = Path(tmp)
        bank = tmp / "bank"
        bank.mkdir()
        rng = np.random.default_rng(280)
        for split, n in (("train", 40), ("val", 32), ("test", 16)):
            x = rng.normal(size=(n, 16, 16, 16)).astype("float32")
            y = (x * .8 + rng.normal(size=x.shape) * .2).astype("float32")
            for key, scans in (("t1", x), ("flair", y)):
                np.save(bank / f"{split}_{key}.npy", scans)
            np.save(bank / f"{split}_ids.npy", np.array([f"fake_{split}_{i}" for i in range(n)]))
        flags = "--pool tail --t1key t1 --real --jitter 1 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 8 --code-batches 50 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --device cpu".split()
        parent = tmp / "parent"
        invoke(HERE.parent / "stage267/warm.py",
               [bank, parent, "cold", 50, 50, *flags], HERE / "smoke_parent.log")
        start = torch.load(parent / "model_00050.pt", map_location="cpu", weights_only=True)
        for arm in ("H", "C", "F"):
            branch = tmp / arm
            invoke(HERE / "warm.py", [bank, branch, "cold", 100, 50, *flags,
                   "--branch-from", parent / "model_00050.pt", "--freeze-part", arm,
                   "--branch-step", 50], HERE / f"smoke_{arm}.log")
            report = json.loads((branch / "report.json").read_text())
            assert [r["step"] for r in report["history"]] == [50, 100]
            assert report["history"][0]["heldout"] == json.loads((parent / "report.json").read_text())["history"][-1]["heldout"] or abs(
                report["history"][0]["heldout"]["heldout_loss"] -
                json.loads((parent / "report.json").read_text())["history"][-1]["heldout"]["heldout_loss"]) <= 1e-6
            end = torch.load(branch / "model_00100.pt", map_location="cpu", weights_only=True)
            updates = report["history"][-1]["branch_audit"]
            for view, encoder in (("T1", "encoder"), ("FLAIR", "encoder_v1")):
                for kind, indices in (("conv", (0, 2, 4, 6)), ("head", (9,))):
                    names = [f"{encoder}.net.{i}.{p}" for i in indices for p in ("weight", "bias")]
                    same = all(torch.equal(start["model"][k], end["model"][k]) for k in names)
                    active = arm == "F" or (arm == "H" and kind == "head") or (arm == "C" and kind == "conv")
                    assert same == (not active) and updates[f"{view}_{kind}"]["unchanged"] == same
            print(arm, "source held-out loss reproduced; correct groups updated, frozen tensors exact", flush=True)
        print("STAGE 280 SMOKE PASSES", flush=True)


if __name__ == "__main__":
    main()
