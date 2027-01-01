"""Stage 400, the GPU program on made-up scans (stage 384's made-up world, no real person): python test_export400.py WORLD_ADNI WORK. Spoilt inputs must stop it."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import export400 as E
import one367
import window330 as W

world, work = Path(sys.argv[1]), Path(sys.argv[2])
dev = "cuda" if torch.cuda.is_available() else "cpu"
small = np.load(world / "stage212/parcels212.npz")["GEO256"]
kept, lost = E.pieces_of(np.load(Path(W.__file__).parent / "maps330.npz")["GEO16"], small)
print(f"pieces {len(kept)}, voxels lost {lost:.4%}")
# 1. a cell's place: a network whose weights only average, on a ramp, must give the middle of the cell's cube
net = one367.network()
with torch.no_grad():
    for m in net:
        if isinstance(m, torch.nn.Conv3d):
            m.weight.zero_(); m.bias.zero_(); m.weight[:, 0] = 1 / 64
ramp = (100 + torch.arange(96.0))[None, None, :, None, None].expand(1, 1, 96, 96, 96)
for upto, edge in ((4, 4), (6, 8)):
    got = net[:upto](ramp)[0, 0, :, 96 // edge // 2, 96 // edge // 2].detach().numpy()
    want = 100 + np.arange(96 // edge) * edge + (edge - 1) / 2
    assert np.abs(got - want)[2:-2].max() < 1e-3, (edge, got, want)
print("cells sit where the averages take them to be")
# 2. a weight moved by one cell is seen by gate E1
labels, *_, mine = E.window_labels("g09", kept, small)
w = E.shares(labels, len(mine), 4)
assert abs(w.sum() * 64 - sum(p[2] for p in mine)) < 1e-6
t = lambda x: torch.as_tensor(x, dtype=torch.float32)
good, bad = E.check_maps(labels, len(mine), 4, t(w), "cpu"), E.check_maps(labels, len(mine), 4, t(np.roll(w, 1, axis=1)), "cpu")
assert good <= E.MAP_TOL < bad
print(f"E1: right {good:.1e}, moved by a cell {bad:.1e}")


# 3. the whole program
def link(name):
    a = work / name
    for d in ("bank_n4_192", "stage212", "stage352", "runs"):
        a.mkdir(parents=True, exist_ok=True); (a / d).symlink_to(world / d)
    for d in ("boxes", "curves", "joined"):
        (a / "stage330").mkdir(exist_ok=True); (a / "stage330" / d).symlink_to(world / "stage330" / d)
    (a / "stage330/exports").mkdir()
    for f in (world / "stage330/exports").iterdir():
        (a / "stage330/exports" / f.name).symlink_to(f)
    (a / "stage384").mkdir(); (a / "stage384/ids.npy").symlink_to(world / "stage384/ids.npy")
    return a


def step0(a):
    """The made-up world has the untrained codes of seed 42 only: seeds 1 and 2 are made here by a pass of their own."""
    ids = {s: np.load(world / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in E.SPLITS}
    cuts = np.cumsum([len(v) for v in ids.values()])[:-1]
    for seed in (1, 2):
        for g in E.REGIONS:
            torch.manual_seed(seed)
            net = one367.network().to(dev)
            _, mask = W.region_mask(16, g)
            sides = mask[W.box_of(mask)].shape
            at = tuple(slice((96 - n) // 2, (96 - n) // 2 + n) for n in sides)
            out = []
            for v in E.VIEWS:
                x = np.concatenate([np.load(W.cut_file(world / "stage330/boxes", 16, g, s, v)) for s in E.SPLITS])
                z = np.zeros((len(x), 1, 96, 96, 96), np.float32); z[(slice(None), 0, *at)] = x
                with torch.no_grad():
                    out.append(torch.cat([net(torch.from_numpy(z[i : i + 5]).to(dev)) for i in range(0, len(z), 5)]).cpu().numpy())
            x = np.stack(out)
            np.savez(a / "stage330/exports" / f"{E.Q.RUN.format(r=g, k='aeenc', s=seed)}_step00000.npz", **{f"code_{s}": p for s, p in zip(E.SPLITS, np.split(x, cuts, axis=1))}, **{f"ids_{s}": v for s, v in ids.items()})


def run(a):
    r = subprocess.run([sys.executable, E.__file__, "--adni", str(a), "--out", str(a / "stage400")], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1]


def real(path):
    """A copy in place of the link."""
    data = path.resolve().read_bytes(); path.unlink(); path.write_bytes(data)
    return path


good = work / "good"
if not (good / "stage400/report.json").exists():
    link("good"); step0(good)
code, last = run(good)
print("whole program:", code, last); assert code == 0 and last == "EXPORT COMPLETE"
d = np.load(good / "stage400/avg/c0_g09.npz"); print({k: d[k].shape for k in ("p4", "p8")}, json.loads((good / "stage400/report.json").read_text())["gates"])
# against a second way: the layer spread out over the 1 mm voxels and averaged over a piece's voxels
x = np.concatenate([np.load(W.cut_file(world / "stage330/boxes", 16, "g09", s, "flair")) for s in E.SPLITS])[3]
labels, at, *_ = E.window_labels("g09", kept, small)
z = torch.zeros(1, 1, 96, 96, 96); z[(0, 0, *at)] = torch.from_numpy(x).float()
E.Q.RUNS = E.RUNS
n1 = one367.network(); n1.load_state_dict(E.Q.weights_of(good, "c0", "g09")[0][1]); n1.to(dev)  # this card rounds convolutions more coarsely (TF32) than the processor, by 5e-05 here
with torch.no_grad():
    for k, upto, edge in (("p4", 4, 4), ("p8", 6, 8)):
        big = n1[:upto](z.to(dev))[0].double().cpu().numpy().repeat(edge, 1).repeat(edge, 2).repeat(edge, 3)
        far = max(np.abs(big[:, labels == p].mean(1) - d[k][1, 3, p]).max() for p in range(labels.max() + 1)); size = np.abs(d[k][1]).max(); print(k, f"second way {far:.1e}, largest value {size:.1f}"); assert far < 1e-5 * max(size, 1)


def spoilt(name, do, want):
    a = link(name)
    for f in (good / "stage330/exports").iterdir():
        if not (a / "stage330/exports" / f.name).exists():
            (a / "stage330/exports" / f.name).symlink_to(f)
    do(a)
    code, last = run(a)
    print(f"{name}: exit {code}: {last}"); assert code != 0 and want in last, last


def other_people(a):
    f = real(a / "stage384/ids.npy"); x = np.load(f); x[[0, 1]] = x[[1, 0]]; np.save(f, x)


def step0_of_seed_2(a):
    p = a / "stage330/exports"; one, two = (p / f"{E.Q.RUN.format(r='g00', k='aeenc', s=s)}_step00000.npz" for s in (1, 2)); os.unlink(one); one.symlink_to(two.resolve())


def code_changed(a):
    (a / "stage330/joined").unlink(); (a / "stage330/joined").mkdir()
    for f in (world / "stage330/joined").iterdir():
        (a / "stage330/joined" / f.name).symlink_to(f)
    f = real(a / "stage330/joined/F16_s1.npz"); d = dict(np.load(f)); d["code_val"] = d["code_val"] * 1.01; np.savez(f, **d)


def scan_nan(a):
    (a / "stage330/boxes").unlink(); (a / "stage330/boxes").mkdir()
    for f in (world / "stage330/boxes").iterdir():
        (a / "stage330/boxes" / f.name).symlink_to(f)
    f = real(a / "stage330/boxes/GEO16_g00_val_t1.npy"); x = np.load(f).astype(np.float32); x[0, x.shape[1] // 2] = np.nan; np.save(f, x)


spoilt("other_people", other_people, "E2")
spoilt("wrong_seed", step0_of_seed_2, "E3")
spoilt("code_changed", code_changed, "E3")
spoilt("scan_nan", scan_nan, "E4")
print("EXPORT TESTS PASS")
