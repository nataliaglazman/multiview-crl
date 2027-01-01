"""Stage 406, the GPU program on made-up scans (stage 384's made-up world, no real person): python test_export406.py WORLD_ADNI WORK. Spoilt inputs must stop it."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import export406 as E

world, work = Path(sys.argv[1]), Path(sys.argv[2])
dev = "cuda" if torch.cuda.is_available() else "cpu"
small = np.load(world / "stage212/parcels212.npz")["GEO256"]
labels = E.boxes_1mm(small)
# 1. a cell's place: a network whose weights only average, on a ramp, must give the middle of the cell's cube
net = E.network()
with torch.no_grad():
    for m in net:
        if isinstance(m, torch.nn.Conv3d):
            m.weight.zero_(); m.bias.zero_(); m.weight[:, 0] = 1 / 64
ramp = (100 + torch.arange(192.0))[None, None, :, None, None].expand(1, 1, 192, 64, 64)
for upto, edge in ((4, 4), (6, 8)):
    got = net[:upto](ramp)[0, 0, :, 32 // edge, 32 // edge].detach().numpy()
    want = 100 + np.arange(192 // edge) * edge + (edge - 1) / 2
    assert np.abs(got - want)[2:-2].max() < 1e-3, (edge, got, want)
print("cells sit where the averages take them to be")
t = lambda x: torch.as_tensor(x, dtype=torch.float32)
for edge in (4, 8):
    w = E.shares(labels, edge)
    good, bad = E.check_maps(labels, edge, t(w), "cpu"), E.check_maps(labels, edge, t(np.roll(w, 1, axis=1)), "cpu")
    assert good <= E.MAP_TOL < bad
    print(f"E1 {edge} mm: right {good:.1e}, moved by a cell {bad:.1e}")


# 2. the whole program
def scans(split, view):
    return np.load(world / f"bank_n4_192/{split}_{view}.npy", mmap_mode="r")


def codes(weights):
    out = []
    for v, view in enumerate(E.VIEWS):
        net = E.network(); net.load_state_dict(weights[v]); net.to(dev)
        with torch.no_grad():
            out.append([torch.cat([net(torch.from_numpy(np.array(x[i : i + 7])).to(dev).float()[:, None]).cpu() for i in range(0, len(x), 7)]).numpy() for x in (scans(s, view) for s in E.SPLITS)])
    return {s: np.stack([out[0][j], out[1][j]]) for j, s in enumerate(E.SPLITS)}


def link(name):
    a = work / name
    a.mkdir(parents=True)
    for d in ("bank_n4_192", "stage212"):
        (a / d).symlink_to(world / d)
    (a / "stage384").mkdir(); (a / "stage384/ids.npy").symlink_to(world / "stage384/ids.npy")
    return a


def make(a):
    ids = {s: np.load(world / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in E.SPLITS}
    for seed in E.SEEDS:
        begin = E.start(seed)
        val = codes(begin)["val"].astype(np.float64)
        r = np.array([np.corrcoef(val[0][:, u], val[1][:, u])[0, 1] for u in range(512)])
        for loss, salt in (("aeenc", 1), ("aerecon", 2)):
            folder = a / "runs" / E.RUN.format(loss, seed); folder.mkdir(parents=True)
            (folder / "report.json").write_text(json.dumps({"history": [{"step": 0, "heldout": {"cross_view_code_r": round(float(np.nanmean(np.abs(r))), 5)}}, {"step": 2000}]}))
            for step in (E.STEP[seed], E.END):
                g = torch.Generator().manual_seed(1000 * seed + 10 * salt + (step == E.END))
                w = [{k: x + .3 * x.std() * torch.randn(x.shape, generator=g) for k, x in m.items()} for m in begin]
                torch.save({"model": {f"{p}.net.{k}": x for p, m in zip(("encoder", "encoder_v1"), w) for k, x in m.items()}, "step": step}, folder / f"model_{step:05d}.pt")
                kind = {("aeenc", False): "c", ("aerecon", False): "a", ("aeenc", True): "ce", ("aerecon", True): "ae"}[loss, step == E.END]
                path = E.saved_file(a, kind, seed)
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(path, **{f"code_{s}": x for s, x in codes(w).items()}, **{f"ids_{s}": x for s, x in ids.items()})


def run(a):
    r = subprocess.run([sys.executable, E.__file__, "--adni", str(a), "--out", str(a / "stage406")], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1]


good = work / "good"
if not (good / "made").exists():
    make(link("good")); (good / "made").touch()
code, last = run(good)
print("whole program:", code, last); assert code == 0 and last == "EXPORT COMPLETE"
report = json.loads((good / "stage406/report.json").read_text())
print(json.dumps(report["gates"])[:1500], report["seconds"], "s")
assert len(report["gates"]["E3 largest gap to the saved codes, of a unit's spread"]) == 18 and len(list((good / "stage406").glob("*[0-9].npz"))) == 30
# against a second way: each layer spread out over the 1 mm voxels and averaged over a box's voxels
sizes = [len(scans(s, "t1")) for s in E.SPLITS]
for run_name, v, row in (("c1", 1, sizes[0] + 3), ("ae4", 0, 2), ("u5", 1, sum(sizes) - 1)):
    s = 0 if row < sizes[0] else 1 if row < sizes[0] + sizes[1] else 2
    x = torch.from_numpy(np.array(scans(E.SPLITS[s], E.VIEWS[v])[row - sum(sizes[:s])])).float()[None, None].to(dev)
    net = E.network(); net.load_state_dict(E.weights_of(good, run_name)[v]); net.to(dev)
    d = np.load(good / f"stage406/{run_name}.npz")
    with torch.no_grad():
        for k, upto, edge, ch in (("p4", 4, 4, 32), ("p8", 6, 8, 64)):
            m = net[:upto](x)[0].double().cpu().numpy()
            got = d[k].reshape(2, len(d[k][0]), 256, ch)[v, row]
            far = 0
            for b in range(0, 256, 5):
                at = np.argwhere(labels == b) // edge
                far = max(far, np.abs(m[:, at[:, 0], at[:, 1], at[:, 2]].mean(1) - got[b]).max())
            size = np.abs(got).max(); print(run_name, k, f"second way {far:.1e}, largest value {size:.2f}"); assert far < 1e-5 * max(size, 1)
        assert np.abs(net[:11](x)[0].cpu().numpy() - d["last"][v, row]).max() < 1e-4 * np.abs(d["last"][v, row]).max()
# the true start is not a one-channel draw
torch.manual_seed(1)
assert not np.allclose(E.network()[0].weight.detach().numpy(), E.start(1)[0]["0.weight"].numpy())
two = E.start(1); assert all(torch.equal(two[0][k], two[1][k]) for k in two[0])
print("starts: both scans' networks begin alike, and not as a one-channel draw")


def spoilt(name, do, want):
    a = link(name)
    for d in good.iterdir():
        if d.name.startswith("stage") and (d / "exports").exists():
            (a / d.name / "exports").mkdir(parents=True)
            for f in (d / "exports").iterdir():
                (a / d.name / "exports" / f.name).symlink_to(f)
    for d in (good / "runs").iterdir():
        (a / "runs" / d.name).mkdir(parents=True)
        for f in d.iterdir():
            (a / "runs" / d.name / f.name).symlink_to(f)
    do(a)
    code, last = run(a)
    print(f"{name}: exit {code}: {last[:200]}"); assert code != 0 and want in last, last


def replace(link_path, change):
    d = change(link_path.resolve()); link_path.unlink(); return d


def other_people(a):
    f = a / "stage384/ids.npy"; x = replace(f, np.load); x[[0, 1]] = x[[1, 0]]; np.save(f, x)


def code_changed(a):
    f = E.saved_file(a, "a", 4); d = replace(f, lambda p: dict(np.load(p))); d["code_val"] = d["code_val"] + .01 * d["code_val"].std(); np.savez(f, **d)


def other_step(a):
    d = a / "runs" / E.RUN.format("aerecon", 1); f = d / "model_10000.pt"; f.unlink(); f.symlink_to((good / "runs" / d.name / "model_20000.pt"))


def other_start(a):
    f = a / "runs" / E.RUN.format("aerecon", 2) / "report.json"; d = replace(f, lambda p: json.loads(p.read_text())); d["history"][0]["heldout"]["cross_view_code_r"] += .003; f.write_text(json.dumps(d))


def scan_nan(a):
    (a / "bank_n4_192").unlink(); (a / "bank_n4_192").mkdir()
    for f in (world / "bank_n4_192").iterdir():
        (a / "bank_n4_192" / f.name).symlink_to(f)
    f = a / "bank_n4_192/val_flair.npy"; f.unlink(); shutil.copy(world / "bank_n4_192/val_flair.npy", f)
    x = np.lib.format.open_memmap(f, mode="r+"); x[0, 96, 96, 96] = np.nan; x.flush()


if len(sys.argv) < 4:
    spoilt("other_people", other_people, "E2")
    spoilt("code_changed", code_changed, "E3")
    spoilt("other_step", other_step, "E3")
    spoilt("other_start", other_start, "E5")
    spoilt("scan_nan", scan_nan, "E4")
    print("EXPORT TESTS PASS")
