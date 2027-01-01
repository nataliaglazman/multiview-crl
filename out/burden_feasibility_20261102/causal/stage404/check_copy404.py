"""Stage 404's trainer copy against stage 353's, on the CPU under deterministic algorithms, on made-up scans (rules: RULES.md, gate G1). S's command (contrastive, look-alike batches). With the new options
left out, or set to the recipe's values, the copy must leave the same weights and losses to the last bit; with another temperature, batch size or learning rate it must not.
   python check_copy404.py BANK WORK   (from the repo root; BANK: world353.py's made-up scans)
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
BASE = "--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 4 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --device cpu".split()
N31, N63 = ["--code-neighbours", "31"], ["--code-neighbours", "63"]
RUNS = {"old": ("stage353", N31), "new": ("stage404", N31), "same": ("stage404", N31 + ["--batch-size", "32", "--tau", "0.1", "--lr", "1e-4"]), "old_lr": ("stage353", N31 + ["--lr", "3e-4"]),
        "B": ("stage404", N31 + ["--lr", "3e-4"]), "C": ("stage404", N31 + ["--tau", "0.05"]), "D": ("stage404", N63 + ["--batch-size", "64"])}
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


report = lambda r: json.loads((work / r / "report.json").read_text())
history = lambda r: report(r)["history"]
log = lambda r: (work / f"{r}.log").read_text()
ok = True
for a, b, same in (("old", "new", True), ("old", "same", True), ("old_lr", "B", True), ("old", "B", False), ("old", "C", False), ("old", "D", False)):
    g = [gap(a, b, s) for s in (6, 12)]
    good = (max(g) == 0 and history(a) == history(b)) if same else min(g) > 1e-5
    ok &= good
    print(f"{b} against {a}: largest difference in any weight at steps 6 and 12: {g[0]:.1e}, {g[1]:.1e}; held-out loss {history(a)[-1]['heldout']['heldout_loss']:.5f} and {history(b)[-1]['heldout']['heldout_loss']:.5f}: {'as it should be' if good else 'WRONG'}")
# what each set-up's log and report say, as the job's check will read them
said = {"B": "learning rate 0.0003 (stage 353)", "C": "global InfoNCE temperature 0.05 scaled by 0.5", "D": "batch size 64 (stage 404)"}
for k, line in said.items():
    here = [r for r in RUNS if line in log(r)]
    good = here == ([k, "old_lr"] if k == "B" else [k]) or sorted(here) == sorted([k, "old_lr"] if k == "B" else [k])
    ok &= good
    print(f"'{line}' is in the logs of {here}: {'as it should be' if good else 'WRONG'}")
start = {r: history(r)[0]["heldout"]["top1"]["mean"] for r in RUNS}
good = max(start.values()) - min(start.values()) <= 1e-9
ok &= good
print(f"new people matched before training, every run: {sorted(set(round(v, 4) for v in start.values()))}: {'as it should be' if good else 'WRONG'}")
keys = {k: report("D")["args"].get(k) for k in ("batch_size", "tau", "lr", "code_neighbours")}, {k: report("new")["args"].get(k) for k in ("batch_size", "tau", "lr", "code_neighbours")}
print("report args of D and of the copy with the options left out:", keys)
(H / "check_copy404.txt").write_text(f"CHECK COPY 404 {'PASSES' if ok else 'FAILS'}\n")
print("CHECK COPY 404", "PASSES" if ok else "FAILS")
sys.exit(not ok)
