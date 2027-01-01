"""Stage 442's trainer copy, on made-up scans on the processor (deterministic).   python check442.py WORK   (from the repo root)
1. With the new options left out it trains exactly as stage 404's: the two kinds of network, same weights and losses to the last bit. 2. Each option does what it says. 3. A run that is stopped and started again ends as an unbroken one."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

H, ROOT, PY = Path(__file__).resolve().parent, Path.cwd(), sys.executable
D, C = H.parents[1], H.parent
work = Path(sys.argv[1])
work.mkdir(parents=True)
bank = work / "bank"
subprocess.run([PY, str(C / "stage353/world353.py"), "bank", str(bank)], check=True)
rng = np.random.default_rng(0)
people = {s: len(np.load(bank / f"{s}_ids.npy")) for s in ("train", "val")}
np.savez(work / "groups.npz", names=np.array(["one", "two"]), **{s: rng.permutation(np.arange(n) % 2) for s, n in people.items()})
BASE = "--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --device cpu".split()
CON, AE = "--code-batches 4 --code-neighbours 63 --batch-size 64".split(), "--uniform --lr 3e-4 --recon-only".split()
T = str(work / "groups.npz")
NEW = ["--move", "--look", "strong"]
FROM_CON, FROM_AE = (["--continue-from", str(work / r / "model_00012.pt")] for r in ("con404", "ae404"))
CF, AF, CS = [*CON, *FROM_CON, *NEW], [*AE, *FROM_AE, *NEW, "--same-code", "auto"], [*CON, *FROM_CON, "--scanner-batches", T]
RUNS = {"con404": ("stage404", CON), "con442": ("stage442", CON), "ae404": ("stage404", AE), "ae442": ("stage442", AE), "CF": ("stage442", CF), "AF": ("stage442", AF), "CS": ("stage442", CS),
        "con_on": ("stage442", [*CON, *FROM_CON]), "ae_on": ("stage442", [*AE, *FROM_AE]), "move": ("stage442", [*CON, *FROM_CON, "--move"]), "AF0": ("stage442", [*AE, *FROM_AE, *NEW])}


def start(name, stage, more, steps, extra=()):
    env = dict(os.environ, PYTHONPATH=":".join(map(str, (C / stage, D, ROOT / "out/regional_pilot_20261028/shim", ROOT))), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with open(work / f"{name}.log", "a") as log:
        return subprocess.run([PY, str(C / "stage301/det301.py"), str(C / stage / "warm.py"), str(bank), str(work / name), "cold", str(steps), "6", *BASE, *more, *extra], env=env, stdout=log, stderr=subprocess.STDOUT).returncode


for name, (stage, more) in RUNS.items():
    start(name, stage, more, 12)
    if not (work / f"{name}.log").read_text().rstrip().endswith("DONE"):
        sys.exit(f"{name} failed: " + (work / f"{name}.log").read_text()[-900:])
import torch  # noqa: E402

ok = True


def say(what, good):
    global ok
    ok &= bool(good)
    print(f"{what}: {'as it should be' if good else 'WRONG'}", flush=True)


def gap(a, b, step=12):
    x, y = (torch.load(work / r / f"model_{step:05d}.pt", map_location="cpu", weights_only=False) for r in (a, b))
    return max(float((x[p][k].double() - y[p][k].double()).abs().max()) for p in ("model", "pool") for k in x[p] if x[p][k].numel())


history = lambda r: json.loads((work / r / "report.json").read_text())["history"]
for a, b in (("con404", "con442"), ("ae404", "ae442")):
    say(f"{b} with the options left out against {a}, largest difference in a weight {gap(a, b):.1e}, evaluations equal", gap(a, b) == 0 and history(a) == history(b))
for a, b in (("con_on", "CF"), ("con_on", "CS"), ("con_on", "move"), ("move", "CF"), ("ae_on", "AF0"), ("AF0", "AF")):
    say(f"{b} differs from {a} by {gap(a, b):.1e}", gap(a, b) > 1e-6)
pick = lambda r, k: {v: r["heldout"][v] for v in ("heldout_loss", "top1", "effective_rank")} | {"recon": r.get("heldout_recon")}
for a, b in (("con404", "CF"), ("con404", "CS"), ("ae404", "AF"), ("ae404", "ae_on")):
    say(f"{b} starts as the saved network {a} ends (all evaluations equal)", pick(history(b)[0], 0) == pick(history(a)[-1], 0))
load = lambda r: torch.load(work / r / "model_00012.pt", map_location="cpu", weights_only=False)["recon"]
say("the decoders were continued too, and the rebuilding weight kept", load("AF")["weight"] == load("ae404")["weight"] and 0 < max(float((load("AF")["decoders"][k] - v).abs().max()) for k, v in load("ae404")["decoders"].items()) < 0.05)

sys.path[:0] = [str(H), str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
import data.cluster_batches as cb  # noqa: E402
import move442 as M  # noqa: E402
import warm  # noqa: E402

code, group = rng.standard_normal((300, 20)), rng.integers(0, 3, 300)
near = warm.group_neighbours(code, group, 63)
z = (code - code.mean(0)) / code.std(0)
by_hand = [set(sorted((j for j in range(300) if group[j] == group[i] and j != i), key=lambda j: ((z[i] - z[j]) ** 2).sum())[:63]) for i in range(300)]
say("the look-alikes are the nearest 63 of the same scanner group, recomputed by hand", all(set(r) == h for r, h in zip(near.tolist(), by_hand)))
say("with one group they are the usual look-alikes", np.array_equal(warm.group_neighbours(code, np.zeros(300, int), 63), cb.nearest_neighbours(code, 63)))
batches = [b for s in [cb.NeighbourhoodBatchSampler(near, 64, 1, 0.0)] for _ in range(250) for b in s]
say("every batch holds 64 people of one group", all(len(set(b)) == 64 and len(set(group[b])) == 1 for b in batches))
share, due = np.bincount([group[b[0]] for b in batches]) / len(batches), np.bincount(group) / 300
say(f"groups come up as often as they have people (largest gap {abs(share - due).max():.3f})", abs(share - due).max() < 0.02)

g = torch.Generator().manual_seed(0)
x = torch.nn.functional.interpolate(torch.randn(8, 1, 6, 6, 6, generator=g), size=48, mode="trilinear") + 3
r2 = ((torch.stack(torch.meshgrid(*[torch.arange(48.0) - 23.5] * 3, indexing="ij")) / torch.tensor([20.0, 22, 17]).view(3, 1, 1, 1)) ** 2).sum(0)
b = (r2 < 1).expand(8, 1, 48, 48, 48)
x = torch.where(b, x, 0)
flat = lambda v: torch.stack([w[m] for w, m in zip(v, b)])
f = flat(x)
x = torch.where(b, (x - f.mean(1).view(-1, 1, 1, 1, 1)) / f.std(1, unbiased=False).view(-1, 1, 1, 1, 1), 0)
plans = M.plan(4, 1.0, 48, np.random.default_rng(3), still=0, strength=1.0, kind='nods') + M.plan(4, 1.0, 48, np.random.default_rng(3), still=0, strength=1.0, kind='jumps')
moved, f = M.apply(x, plans), None
f = flat(moved)
say("a moved scan is 0 outside its brain, mean 0 and spread 1 inside", not moved[~b].any() and f.mean(1).abs().max() < 1e-4 and (f.std(1, unbiased=False) - 1).abs().max() < 1e-4)
say("chunks of 1 give the same", torch.allclose(moved, M.apply(x, plans, chunk=1), atol=1e-4))
none = M.apply(x, [(p[0], [(held, np.eye(4)[:3]) for held, _ in p[1]]) for p in plans])
say(f"a movement of zero gives the scan back (largest difference {float((none - x).abs().max()):.1e})", (none - x).abs().max() < 1e-3)


def slow(scan, p, n=48):
    """One scan the long way: every line of the whole 3D transform taken from the head as it stood then."""
    from scipy.ndimage import map_coordinates

    m = scan != 0
    v = np.where(m, scan - scan[m].min(), 0)
    grid = np.stack(np.meshgrid(*[(2 * np.arange(n) + 1) / n - 1] * 3, indexing="ij"), -1)[..., ::-1]
    k = np.fft.fftshift(np.fft.fftn(v), axes=p[0])
    for held, t in p[1]:
        at = grid @ t[:, :3].T + t[:, 3]
        pose = map_coordinates(v, [((at[..., 2 - q] + 1) * n - 1) / 2 for q in range(3)], order=1, mode="constant")
        cut = [slice(None)] * 3
        cut[p[0]] = held
        k[tuple(cut)] = np.fft.fftshift(np.fft.fftn(pose), axes=p[0])[tuple(cut)]
    out = np.abs(np.fft.ifftn(np.fft.ifftshift(k, axes=p[0])))
    return np.where(m, (out - out[m].mean()) / out[m].std(), 0)


far = max(float(np.abs(slow(x[i, 0].double().numpy(), p) - moved[i, 0].numpy()).max()) for i, p in enumerate(plans))
say(f"the same movement computed the long way, with whole 3D transforms (largest difference {far:.1e})", far < 2e-2)
half = M.plan(20000, 1.0, 96, np.random.default_rng(0))
say(f"half of the scans stay still ({np.mean([p is None for p in half]):.3f})", abs(np.mean([p is None for p in half]) - 0.5) < 0.03)
lines = np.bincount([p[0] for p in half if p], minlength=3) / sum(p is not None for p in half)
say(f"lines run left-right, front-back, foot-head in {lines.round(2).tolist()}", abs(lines - M.AXES).max() < 0.02)
say("no scan's lines at the centre move", all(not held[48] for p in half if p for held, _ in p[1]))
say("nothing moves at the start of the ramp", all(p is None for p in M.plan(100, 0.0, 96, np.random.default_rng(0))))

import disturb442 as L  # noqa: E402
sys.path.insert(0, str(C / "stage266"))
import augment266 as A  # noqa: E402

for name, strength in (("strong", L.STRONG), ("moderate", {"gamma": 0.3, "bias": 0.1, "blur": 0.0, "noise": 0.05}), ("a tenth of the ramp", {k: 0.1 * v for k, v in L.STRONG.items()})):
    old = A.intensity(x[:, 0].double(), x[:, 0] != 0, generator=torch.Generator().manual_seed(5), **strength)
    new = L.look(x[:, 0].double(), generator=torch.Generator().manual_seed(5), **strength)
    say(f"the look, {name}, equals stage 266's from the same draws (largest difference {float((old - new).abs().max()):.1e})", (old - new).abs().max() < 1e-9)
d = L.Disturber(np.random.default_rng(1), 100, True, L.STRONG)
one, two = d(x, 100), d(x, 100)
say("two versions of a scan differ, and full strength is reached after 40% of the steps", (one - two).abs().max() > 0.1 and [round(d.ramp(k), 3) for k in (0, 20, 40, 100)] == [0, 0.5, 1, 1])

import re  # noqa: E402

w = re.search(r"penalty: weight ([0-9.]+), .*\(([0-9.]+)\)", (work / "AF.log").read_text())
say(f"the penalty's weight {w[1]} is .7 of the loss {w[2]} (both scans added; the saved network's loss on new people is {history('ae404')[-1]['heldout_recon']:.4f} a scan)", abs(float(w[1]) - 0.7 * float(w[2])) < 1e-4)

# stopped after a save and started again, for both networks
for name, more in (("CF", CF), ("AF", AF)):
    env_more = ["--resume-every", "4"]
    env = dict(os.environ, PYTHONPATH=":".join(map(str, (H, D, ROOT / "out/regional_pilot_20261028/shim", ROOT))), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    folder = work / f"{name}_again"
    with open(work / f"{name}_again.log", "w") as log:
        p = subprocess.Popen([PY, str(C / "stage301/det301.py"), str(H / "warm.py"), str(bank), str(folder), "cold", "12", "6", *BASE, *more, *env_more], env=env, stdout=log, stderr=subprocess.STDOUT)
        import time

        while p.poll() is None and not (folder / "resume.pt").exists():
            time.sleep(0.02)
        p.kill(), p.wait()
    start(f"{name}_again", "stage442", more, 12, env_more)
    said = (work / f"{name}_again.log").read_text()
    say(f"{name} stopped and started again ends as the unbroken run (largest difference {gap(name, name + '_again'):.1e})", "resumed at step" in said and gap(name, name + "_again") == 0)
(H / "check442.txt").write_text(f"CHECK 442 {'PASSES' if ok else 'FAILS'}\n")
print("CHECK 442", "PASSES" if ok else "FAILS")
sys.exit(not ok)
