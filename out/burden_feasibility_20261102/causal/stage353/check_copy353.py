"""Stage 353's trainer copy against stage 301's trainer, on the CPU under deterministic algorithms, on made-up scans (rules: NOTES.md). The copy at the recipe's rate must leave the same
weights and losses to the last bit, with and without --lr 1e-4, for random and look-alike batches; at 3e-4 it must not.   python check_copy353.py BANK WORK   (from the repo root)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

H, ROOT = Path(__file__).resolve().parent, Path.cwd()
D = H.parents[1]
bank, work = Path(sys.argv[1]), Path(sys.argv[2])
work.mkdir(parents=True)
BASE = "--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --recon-only --device cpu".split()
BATCH = {"uniform": ["--uniform"], "alike": ["--code-batches", "4", "--code-neighbours", "31"]}
RUNS = {"old_uniform": ("stage301", "uniform", []), "new_uniform": ("stage353", "uniform", []), "same_uniform": ("stage353", "uniform", ["--lr", "1e-4"]), "high_uniform": ("stage353", "uniform", ["--lr", "3e-4"]),
        "old_alike": ("stage301", "alike", []), "same_alike": ("stage353", "alike", ["--lr", "1e-4"])}
for name, (stage, batch, more) in RUNS.items():
    env = dict(os.environ, PYTHONPATH=":".join(map(str, (H.parent / stage, D, ROOT / "out/regional_pilot_20261028/shim", ROOT))), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    with open(work / f"{name}.log", "w") as log:
        subprocess.run([sys.executable, str(H.parent / "stage301/det301.py"), str(H.parent / stage / "warm.py"), str(bank), str(work / name), "cold", "12", "6", *BASE, *BATCH[batch], *more], env=env, stdout=log, stderr=subprocess.STDOUT)
    if not (work / f"{name}.log").read_text().rstrip().endswith("DONE"):
        sys.exit(f"{name} failed: " + (work / f"{name}.log").read_text()[-800:])


def gap(a, b, step):
    x, y = (torch.load(work / r / f"model_{step:05d}.pt", map_location="cpu", weights_only=False) for r in (a, b))
    assert x["model"].keys() == y["model"].keys() and x["pool"].keys() == y["pool"].keys()
    return max(float((x[p][k].double() - y[p][k].double()).abs().max()) for p in ("model", "pool") for k in x[p] if x[p][k].numel())


history = lambda r: json.loads((work / r / "report.json").read_text())["history"]
ok = True
for a, b, same in (("old_uniform", "new_uniform", True), ("old_uniform", "same_uniform", True), ("old_alike", "same_alike", True), ("old_uniform", "high_uniform", False)):
    g = [gap(a, b, s) for s in (6, 12)]
    good = (max(g) == 0 and history(a) == history(b)) if same else min(g) > 1e-5
    ok &= good
    print(f"{b} against {a}: largest difference in any weight at steps 6 and 12: {g[0]:.1e}, {g[1]:.1e}; held-out rebuilding loss {history(a)[-1]['heldout_recon']:.5f} and {history(b)[-1]['heldout_recon']:.5f}: {'as it should be' if good else 'WRONG'}")
print("CHECK COPY 353", "PASSES" if ok else "FAILS")
sys.exit(not ok)
