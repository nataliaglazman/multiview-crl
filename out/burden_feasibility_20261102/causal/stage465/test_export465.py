"""Stage 465: the export on a made-up cluster folder (random networks, noise pictures), and that its checks stop it. No real data.   python test_export465.py FOLDER
The saved ADNI numbers are made another way: the trainer's own FlatEncoder, one person at a time, each box's mean over its 2 mm voxels of the map spread out over them."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import warm

import export465 as E
import netlist as N

T = Path(sys.argv[1])
shutil.rmtree(T, ignore_errors=True)
A, r = T / "adni", np.random.default_rng(0)
torch.manual_seed(0)
for d in ("bank_n4_96", "stage425", "stage437", "stage212", "stage460/codes", *N.FRESH.values(), *(w["runs"] for w in N.NET.values())):
    (A / d).mkdir(parents=True, exist_ok=True)
g = np.stack(np.meshgrid(*[np.arange(192) - 95.5] * 3, indexing="ij"))
brain = (g[0] / 70) ** 2 + (g[1] / 88) ** 2 + (g[2] / 72) ** 2 < 1
small = brain.reshape(96, 2, 96, 2, 96, 2).mean((1, 3, 5)) >= .5
at = np.argwhere(small)
seeds = at[r.choice(len(at), 256, replace=False)]
labels = np.full((96,) * 3, -1)
labels[small] = np.concatenate([((x[:, None] - seeds) ** 2).sum(2).argmin(1) for x in np.array_split(at, 50)])
np.savez(A / "stage212/parcels212.npz", GEO256=labels)
norm = lambda x, on: np.where(on, (x - x[on].mean()) / x[on].std(), 0).astype(np.float16)


def person():
    x = r.normal(size=(12, 12, 12)).repeat(16, 0).repeat(16, 1).repeat(16, 2) + .3 * r.normal(size=brain.shape)
    return {192: norm(x, brain), 96: norm(x.reshape(96, 2, 96, 2, 96, 2).mean((1, 3, 5)) + .3 * r.normal(size=small.shape), small)}


people = {"train": 3, "val": 2, "test": 3}
for s, n in people.items():
    np.save(A / f"bank_n4_96/{s}_ids.npy", np.array([f"{s}{i}" for i in range(n)], dtype=object))
    for v in N.VIEWS:
        np.save(A / f"bank_n4_96/{s}_{v}.npy", np.stack([person()[96] for _ in range(n)]))
np.save(A / "stage437/ids.npy", np.array([f"{s}{i}" for s, n in people.items() for i in range(n)]))
ids = ["SABRE/sub-A/ses-1", "ADNI_MRI/sub-B/ses-1", "POPPY/sub-C/ses-1", "EPAD/sub-D/ses-2", "PREVENTAD/sub-E/ses-1", "SABRE/sub-F/ses-1"]
for v in N.VIEWS:
    made = [person() for _ in ids]
    for e, d in N.FRESH.items():
        np.save(A / f"{d}/train_ids.npy", np.array(ids))
        np.save(A / f"{d}/train_{v}.npy", np.stack([x[e] for x in made]))
one, two = A / "stage276/extra192", A / "stage246/extra/bank"
ROWS, STUDY = np.array([3, 0, 4, 2]), np.array([1, 0, 2, 3])
np.savez(A / "stage425/people.npz", rows=ROWS, study=STUDY, who_file=hashlib.sha256((one / "train_ids.npy").read_bytes()).hexdigest())
dev, REAL, want = "cuda" if torch.cuda.is_available() else "cpu", json.loads(Path(N.__file__).with_name("reports.json").read_text()), {}
on, size = labels >= 0, np.bincount(labels[labels >= 0])


def numbers(net, path, rows):
    """(p8, code) one person at a time."""
    p8, code = [], []
    for x in np.load(path)[rows]:
        with torch.no_grad():
            m = net[:4](torch.from_numpy(x.astype(np.float32))[None, None].to(dev))
            code.append(net[4:](m)[0].cpu().numpy())
        big = m[0].cpu().numpy().repeat(4, 1).repeat(4, 2).repeat(4, 3)
        p8.append(np.stack([np.bincount(labels[on], weights=c[on]) / size for c in big], 1).ravel())
    return np.stack(p8), np.stack(code)


for n in N.ALL:
    if n[0] == "z":
        from types import SimpleNamespace

        model = SimpleNamespace(encoder=None, encoder_v1=None)
        warm.ae_arm(model, int(n[1:]), 2, 96, 512)
        warm.cut_residual_channel(model)
        nets = [x.net.to(dev).eval() for x in (model.encoder, model.encoder_v1)]
    else:
        w, full = N.NET[n], [warm.FlatEncoder(1, 96, 512).to(dev).eval() for _ in range(2)]
        f = A / w["runs"] / w["run"]
        f.mkdir()
        (f / "report.json").write_text(json.dumps({"args": REAL[n] | {"bank": f"somewhere{REAL[n]['bank']}"}, "history": []}))
        torch.save({"step": w["step"], "model": {f"{p}{k}": x.cpu() for p, net in zip(("encoder.", "encoder_v1."), full) for k, x in net.state_dict().items()}}, f / f"model_{w['step']:05d}.pt")
        nets = [x.net for x in full]
    parts = [[numbers(net, A / f"bank_n4_96/{s}_{v}.npy", slice(None)) for s in people] for net, v in zip(nets, N.VIEWS)]
    np.savez(A / f"stage437/{N.THEIRS[n[0]]}{n[1:]}.npz", **{k: np.stack([np.concatenate([x[j] for x in p]) for p in parts]).astype(np.float32) for j, k in enumerate(("p8", "code"))})
    new = [numbers(net, two / f"train_{v}.npy", ROWS) for net, v in zip(nets, N.VIEWS)]
    want[n] = {k: np.stack([x[j] for x in new]) for j, k in enumerate(("p8", "code"))}
    if n[0] != "z":  # another order, and a person without volumes
        extra = numbers(nets[0], two / "train_t1.npy", [5])[1], numbers(nets[1], two / "train_flair.npy", [5])[1]
        np.savez(A / f"stage460/codes/{n}.npz", code=np.concatenate([np.stack(extra), want[n]["code"][:, ::-1]], 1), rows=np.r_[5, ROWS[::-1]])


def go(name, *more):
    p = subprocess.run([sys.executable, E.__file__, "--adni", str(A), "--out", str(T / name), *more], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def right(name):
    for n in N.ALL:
        with np.load(T / f"{name}/layers/{n}.npz") as d:
            assert d["rows"].tolist() == ROWS.tolist() and d["study"].tolist() == STUDY.tolist() and d["p8"].shape == (2, 4, 8192)
            for k in ("p8", "code"):
                assert np.abs(d[k] - want[n][k]).max() < 1e-3 * want[n][k].std(), (n, k, np.abs(d[k] - want[n][k]).max())


code, said = go("good")
print(said[-1200:])
assert code == 0 and said.endswith("EXPORT COMPLETE")
right("good")
print("PASS: box averages and codes of the right people, scans and networks, all", len(N.ALL))
for n in ("t42", "z2"):
    (T / f"good/layers/{n}.npz").unlink()
code, said = go("good")
assert code == 0 and "13 networks finished" in said and said.count("\nsaved ") == 2, said
right("good")
print("PASS: a restart makes only the two that are missing")
shutil.copy(T / "good/layers/t42.npz", T / "good/layers/t1.npz")
code, said = go("good")
assert code != 0 and "STOP: E2: the finished file of t1" in said, said
print("PASS: a finished file of another network stops")
shutil.rmtree(T / "good")
(T / "late/seconds").mkdir(parents=True)
(T / "late/seconds/1_1").write_text("3599")
code, said = go("late", "--limit", "3600")
assert code != 0 and "time limit" in said, said
print("PASS: the time of earlier starts counts")


def broken(name, path, change, word):
    keep = path.read_bytes()
    change()
    code, said = go(name)
    path.write_bytes(keep)
    assert code != 0 and f"STOP: {word}" in said, (name, said[-300:])
    assert not list((T / name).glob("layers/*.npz")), name
    shutil.rmtree(T / name)
    print(f"PASS: {name} stops,", said.splitlines()[-1][:150])


def edit(path, change):
    with np.load(path, allow_pickle=True) as d:
        x = dict(d)
    change(x)
    np.savez(path, **x)


def shift(x, k, i):
    x[k][i] += .01 * x[k].std()


model = lambda n: A / N.NET[n]["runs"] / N.NET[n]["run"] / f"model_{N.NET[n]['step']:05d}.pt"
report = lambda n: model(n).with_name("report.json")


def told(n, **new):
    x = json.loads(report(n).read_text())
    x["args"] |= new
    report(n).write_text(json.dumps(x))


broken("the other loss under the name", report("u1"), lambda: told("u1", recon_only="False"), "E1")
broken("another seed", report("t2"), lambda: told("t2", seed="7"), "E1")
broken("trained on more scans", report("p1"), lambda: told("p1", extra_bank="x"), "E1")
broken("the weights of another copy", model("t42"), lambda: shutil.copy(model("t1"), model("t42")), "E3")
f = A / "stage437/u1.npz"
broken("a saved box average of an untrained start that is off", f, lambda: edit(f, lambda x: shift(x, "p8", (1, -1, 77))), "E3: z1 gives ADNI's saved p8")
f2 = A / "stage437/n1.npz"
broken("a saved code that is off", f2, lambda: edit(f2, lambda x: shift(x, "code", (0, -2, 5))), "E3: t1 gives ADNI's saved code")
f3 = A / "stage212/parcels212.npz"
broken("boxes in another order", f3, lambda: np.savez(f3, GEO256=np.where(labels >= 0, 255 - labels, -1)), "E3")
f4 = A / "stage460/codes/q2.npz"
f5 = A / "stage437/ids.npy"
broken("ADNI's people in another order", f5, lambda: np.save(f5, np.load(f5)[::-1]), "E3")
f6 = A / "stage425/people.npz"
broken("a person twice", f6, lambda: edit(f6, lambda x: x.update(rows=np.array([3, 3, 4, 2]))), "E2")
broken("people of other studies", f6, lambda: edit(f6, lambda x: x.update(study=STUDY[::-1])), "E2")
broken("another list at 2 mm", two / "train_ids.npy", lambda: np.save(two / "train_ids.npy", np.array(ids[::-1])), "E2")
broken("2 mm scans in another order", two / "train_flair.npy", lambda: np.save(two / "train_flair.npy", np.load(two / "train_flair.npy")[[2, 1, 0, 3, 4, 5]]), "E4")
broken("one scan twice", two / "train_flair.npy", lambda: shutil.copy(two / "train_t1.npy", two / "train_flair.npy"), "E4")
broken("scans scaled otherwise", two / "train_t1.npy", lambda: np.save(two / "train_t1.npy", np.load(two / "train_t1.npy") * np.float16(1.1)), "E4: the scans are scaled")
keep = f4.read_bytes()  # met when q2 is reached: the networks before it are saved, q2 is not
edit(f4, lambda x: x.update(rows=x["rows"][::-1]))
code, said = go("amigo")
f4.write_bytes(keep)
assert code != 0 and "STOP: E4: q2 gives stage 460's code" in said and not (T / "amigo/layers/q2.npz").exists(), said[-300:]
print("PASS: AMIGO codes that are not stage 460's stop,", said.splitlines()[-1][:120])
print("ALL TESTS PASS")
