"""Gate G1: stage 404's trainer against stage 353's with the AUTOENCODER's flags (stage 353's set-up C), on the processor under deterministic algorithms, on made-up scans. With the batch option left out, or
at 32, it must leave the same weights and losses to the last bit; with 64 it must not, and must write its line. (Stage 404 checked the contrastive flags: check_copy404.txt.)
   python check_copy424.py BANK WORK   (from the repo root; BANK: world424.py's made-up scans)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

H, ROOT = Path(__file__).resolve().parent, Path.cwd()
D = H.parents[1]
bank, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
work.mkdir(parents=True)
BASE = "--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --uniform --lr 3e-4 --recon-only --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --device cpu".split()
RUNS = {"old": ("stage353", []), "new": ("stage404", []), "same": ("stage404", ["--batch-size", "32"]), "H": ("stage404", ["--batch-size", "64"])}
for name, (stage, more) in RUNS.items():
    env = dict(os.environ, PYTHONPATH=":".join(map(str, (H.parent / stage, D, ROOT / "out/regional_pilot_20261028/shim", ROOT))), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    with open(work / f"{name}.log", "w") as log:
        subprocess.run([sys.executable, str(H.parent / "stage301/det301.py"), str(H.parent / stage / "warm.py"), str(bank), str(work / name), "cold", "12", "6", *BASE, *more], env=env, stdout=log, stderr=subprocess.STDOUT)
    if not (work / f"{name}.log").read_text().rstrip().endswith("DONE"):
        sys.exit(f"{name} failed: " + (work / f"{name}.log").read_text()[-800:])


def gap(a, b, step):
    x, y = (torch.load(work / r / f"model_{step:05d}.pt", map_location="cpu", weights_only=False) for r in (a, b))
    assert x["model"].keys() == y["model"].keys() and x["pool"].keys() == y["pool"].keys()
    return max(float((x[p][k].double() - y[p][k].double()).abs().max()) for p in ("model", "pool") for k in x[p] if x[p][k].numel())


history = lambda r: json.loads((work / r / "report.json").read_text())["history"]
ok = True
for a, b, same in (("old", "new", True), ("old", "same", True), ("old", "H", False)):
    g = [gap(a, b, s) for s in (6, 12)]
    good = (max(g) == 0 and history(a) == history(b)) if same else min(g) > 1e-5
    ok &= good
    print(f"{b} against {a}: largest difference in any weight at steps 6 and 12: {g[0]:.1e}, {g[1]:.1e}; rebuild loss on new people {history(a)[-1]['heldout_recon']:.5f} and {history(b)[-1]['heldout_recon']:.5f}: {'as it should be' if good else 'WRONG'}")
for line, due in {"batch size 64 (stage 404)": ["H"], "learning rate 0.0003 (stage 353)": list(RUNS), "reconstruction only (stage 222 A": list(RUNS)}.items():
    here = [r for r in RUNS if line in (work / f"{r}.log").read_text()]
    ok &= here == due
    print(f"'{line}' is in the logs of {here}: {'as it should be' if here == due else 'WRONG'}")
(H / "check_copy424.txt").write_text(f"CHECK COPY 424 {'PASSES' if ok else 'FAILS'}\n")
print("CHECK COPY 424", "PASSES" if ok else "FAILS")
sys.exit(not ok)
