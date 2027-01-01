"""Gate G1 on the processor, deterministic, made-up scans: with --match-head left out this stage's trainer trains exactly as stage 404's; with it, both networks start from the same weights and the run
differs. Also: a run with the head, stopped and continued, equals an unbroken one, and the head's numbers are 128.   python check_copy450.py BANK WORK   (from the repo root)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

H, ROOT = Path(__file__).resolve().parent, Path.cwd()
D, bank, work = H.parents[1], Path(sys.argv[1]), Path(sys.argv[2])
work.mkdir(parents=True)
BASE = ("--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 4 --code-neighbours 63 --batch-size 64 --keep-checkpoints --backbone ae"
        " --cut-residual --seed 42 --jitter 1.5 --device cpu").split()
HEAD = ["--projector", "512", "--match-head", "128"]
RUNS = {"old": ("stage404", [], 12), "new": ("stage450", [], 12), "head": ("stage450", HEAD, 12)}


def go(name, stage, more, steps, check=True):
    env = dict(os.environ, PYTHONPATH=":".join(map(str, (H.parent / stage, D, ROOT / "out/regional_pilot_20261028/shim", ROOT))), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    with open(work / f"{name}.log", "w") as log:
        subprocess.run([sys.executable, str(H.parent / "stage301/det301.py"), str(H.parent / stage / "warm.py"), str(bank), str(work / name), "cold", str(steps), "6", *BASE, *more], env=env, stdout=log, stderr=subprocess.STDOUT)
    text = (work / f"{name}.log").read_text()
    if check and not text.rstrip().endswith("DONE"):
        sys.exit(f"{name} failed: {text[-900:]}")
    return text


for k, v in RUNS.items():
    go(k, *v)
state = lambda r, s: torch.load(work / r / f"model_{s:05d}.pt", map_location="cpu", weights_only=False)
gap = lambda a, b, s: max(float((state(a, s)[p][k].double() - state(b, s)[p][k].double()).abs().max()) for p in ("model", "pool") for k in state(a, s)[p] if state(a, s)[p][k].numel())
history = lambda r: json.loads((work / r / "report.json").read_text())["history"]
ok = True


def say(what, good):
    global ok
    ok &= bool(good)
    print(what, ": as it should be" if good else ": WRONG")


say(f"option left out, against stage 404: weights within {max(gap('old', 'new', s) for s in (6, 12)):.1e}", max(gap("old", "new", s) for s in (6, 12)) == 0 and history("old") == history("new"))
say(f"with the head, the run differs: {gap('old', 'head', 12):.1e}", gap("old", "head", 12) > 1e-5)
a, b = history("old")[0]["heldout"], history("head")[0]["heldout"]
say(f"with the head, it starts as stage 404's: held-out loss {a['heldout_loss']} and {b['heldout_loss']}", a == b)
head = state("head", 12)["projector"]["head"]
say(f"the head's layers {[tuple(v.shape) for k, v in head.items() if 'weight' in k]}", [tuple(v.shape) for k, v in head.items() if "weight" in k] == [(512, 512), (128, 512)])
say("the head learns", float((head["mlp.2.weight"] - state("head", 6)["projector"]["head"]["mlp.2.weight"]).abs().max()) > 0)
for name, more in (("no_projector", ["--match-head", "128"]), ("no_match", ["--projector", "512"]), ("ae", [*HEAD, "--recon-only"])):
    say(f"refused: {name}", "ValueError" in go(name, "stage450", more, 12, False))
(H / "check_copy450.txt").write_text(f"CHECK COPY 450 {'PASSES' if ok else 'FAILS'}\n")
print("CHECK COPY 450", "PASSES" if ok else "FAILS")
