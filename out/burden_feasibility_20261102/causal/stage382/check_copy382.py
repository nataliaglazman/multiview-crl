"""Stage 382's trainer copy against stage 301's, on the CPU under deterministic algorithms, on made-up scans (gate 3; rules: NOTES.md).   python check_copy382.py BANK WORK   (from the repo root)
Without --cube-swap: the same weights, losses and evaluations to the last bit, for look-alike and random batches. With it: the same batches of people, shifts and turns up to the first
rebuild from trained codes, other weights; and a run stopped and continued equals the unbroken one to the last bit. Every batch and every random draw of the shifts is written down by wrap382."""
import hashlib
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
WRAP = '''"""Runs a trainer under deterministic algorithms and writes down, at every step, the batch of people and what the jitter drew. STOP=N: ends right after the save at step N."""
import hashlib, os, sys
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np, torch
torch.use_deterministic_algorithms(True)
import warm
jitter, images, replace, seen = warm.jitter, warm.Bank.images, os.replace, open(os.environ["SEEN"], "a")
def moved(x, shift, degrees, rng, shared=False):
    state = hashlib.sha256(repr(rng.bit_generator.state).encode()).hexdigest()[:12]
    if rng.bit_generator.state["state"]["inc"] == np.random.default_rng(int(os.environ["AUG"])).bit_generator.state["state"]["inc"]:
        seen.write(f"moves {state} scans {hashlib.sha256(x.numpy().tobytes()).hexdigest()[:12]}\\n"); seen.flush()
    return jitter(x, shift, degrees, rng, shared)
def taken(self, rows, device):
    rows = np.asarray(rows)
    if len(rows) == 32 and not np.array_equal(rows, np.arange(rows[0], rows[0] + 32)):
        seen.write("batch " + hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest()[:12] + "\\n"); seen.flush()
    return images(self, rows, device)
def saved(a, b):
    replace(a, b)
    if os.environ.get("STOP") and torch.load(b, map_location="cpu", weights_only=False)["step"] == int(os.environ["STOP"]):
        os._exit(9)
warm.jitter, warm.Bank.images, os.replace = moved, taken, saved
sys.argv = [warm.__file__, *sys.argv[1:]]
sys.exit(warm.main())
'''
(work / "wrap382.py").write_text(WRAP)
BASE = "--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --seed 1 --jitter 1.5 --device cpu".split()
ALIKE, UNIFORM = ["--code-batches", "8", "--code-neighbours", "31"], ["--uniform"]
RUNS = {"old_alike": ("stage301", ALIKE), "new_alike": ("stage382", ALIKE), "old_uniform": ("stage301", UNIFORM), "new_uniform": ("stage382", UNIFORM), "swap": ("stage382", ALIKE + ["--cube-swap"])}


def go(name, stage, more, out=None, **extra):
    env = dict(os.environ, PYTHONPATH=":".join(map(str, (H.parent / stage, D, ROOT / "out/regional_pilot_20261028/shim", ROOT))), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", SEEN=str(work / f"{name}.seen"), AUG="2", **extra)
    with open(work / f"{name}.log", "a") as log:
        return subprocess.run([sys.executable, str(work / "wrap382.py"), str(bank), str(work / (out or name)), "cold", "24", "12", *BASE, *more], env=env, stdout=log, stderr=subprocess.STDOUT).returncode


ends = lambda name: (work / f"{name}.log").read_text().rstrip().endswith("DONE")
for name, (stage, more) in RUNS.items():
    if go(name, stage, more) or not ends(name):
        sys.exit(f"{name} failed: " + (work / f"{name}.log").read_text()[-1200:])
saving = [*RUNS["swap"][1], "--resume-every", "5"]
first, second = go("broken", "stage382", saving, STOP="15"), go("broken", "stage382", saving)
if first != 9 or second or not ends("broken") or "resumed at step 15" not in (work / "broken.log").read_text():
    sys.exit(f"the stopped run: {first}, {second}: " + (work / "broken.log").read_text()[-1200:])


def gap(a, b, step):
    x, y = (torch.load(work / r / f"model_{step:05d}.pt", map_location="cpu", weights_only=False) for r in (a, b))
    assert x["model"].keys() == y["model"].keys() and x["pool"].keys() == y["pool"].keys()
    return max(float((x[p][k].double() - y[p][k].double()).abs().max()) for p in ("model", "pool") for k in x[p] if x[p][k].numel())


history = lambda r: json.loads((work / r / "report.json").read_text())["history"]
seen = lambda r, what: [x.split()[1] for x in (work / f"{r}.seen").read_text().splitlines() if x.startswith(what)]
scans = lambda r: [x.split()[3] for x in (work / f"{r}.seen").read_text().splitlines() if x.startswith("moves")]
ok = True


def tell(good, text):
    global ok
    ok &= bool(good)
    print(f"{'ok' if good else 'WRONG'}: {text}")


for a, b, same in (("old_alike", "new_alike", True), ("old_uniform", "new_uniform", True), ("swap", "broken", True), ("new_alike", "swap", False)):
    g = [gap(a, b, s) for s in (12, 24)]
    tell((max(g) == 0 and history(a) == history(b)) if same else min(g) > 1e-5, f"{b} against {a}: largest difference in any weight at steps 12 and 24: {g[0]:.1e}, {g[1]:.1e}; the evaluations are {'the same' if history(a) == history(b) else 'others'}")
for a, b in (("old_alike", "new_alike"), ("old_uniform", "new_uniform")):
    tell(seen(a, "batch") == seen(b, "batch") and seen(a, "moves") == seen(b, "moves") and scans(a) == scans(b), f"{b}: the batches, moves and scans of {a}")
a, b = seen("old_alike", "batch"), seen("swap", "batch")
tell(a[:8] == b[:8] and a != b, f"swap: the partner's batches in {sum(x == y for x, y in zip(a, b))} of 24 steps, among them all 8 before the first rebuild from trained codes")
tell(seen("old_alike", "moves") == seen("swap", "moves") and len(seen("swap", "moves")) >= 24, "swap: the partner's random state for the shifts and turns at every step")
tell(all(x != y for x, y in zip(scans("old_alike")[-24:], scans("swap")[-24:])), "swap: other scans than the partner's at every step")
tell("cube swap" not in (work / "new_alike.log").read_text() and "allowed places by side" in (work / "swap.log").read_text(), next(x for x in (work / "swap.log").read_text().splitlines() if x.startswith("cube swap")))
print("CHECK COPY 382", "PASSES" if ok else "FAILS", hashlib.sha256((H / "warm.py").read_bytes()).hexdigest()[:12])
sys.exit(not ok)
