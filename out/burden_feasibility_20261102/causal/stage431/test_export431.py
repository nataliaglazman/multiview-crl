"""Stage 431: the export on a made-up cluster folder (random networks, noise pictures), and that its checks stop it. No real data.   python test_export431.py FOLDER
The saved numbers of stages 406 and 425 are made another way here: hooks on the whole network, box averages summed over 1 mm voxels."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

import export406 as W
import export431 as E

T = Path(sys.argv[1])
shutil.rmtree(T, ignore_errors=True)
A, r = T / "adni", np.random.default_rng(0)
for d in ("bank_n4_192", "stage276/extra192", "stage425/codes", "stage406", "stage212", "runs"):
    (A / d).mkdir(parents=True)
shutil.copy(Path(__file__).parents[1] / "stage212/run/parcels212.npz", A / "stage212/parcels212.npz")
small = np.load(A / "stage212/parcels212.npz")["GEO256"]
box = W.boxes_1mm(small)
on, size = box >= 0, np.bincount(box[box >= 0])


def scan():
    x = r.normal(size=(12, 12, 12)).repeat(16, 0).repeat(16, 1).repeat(16, 2) + .3 * r.normal(size=box.shape)
    return np.where(on, (x - x[on].mean()) / x[on].std(), 0).astype(np.float16)


sizes = {"train": 3, "val": 2, "test": 2}
for s, n in sizes.items():
    np.save(A / f"bank_n4_192/{s}_ids.npy", np.array([f"{s}{i}" for i in range(n)], dtype=object))
    for v in E.VIEWS:
        np.save(A / f"bank_n4_192/{s}_{v}.npy", np.stack([scan() for _ in range(n)]))
np.save(A / "stage406/ids.npy", np.array([f"{s}{i}" for s, n in sizes.items() for i in range(n)]))
extra = A / "stage276/extra192"
np.save(extra / "train_ids.npy", np.array([f"SABRE/sub-{i}/ses-1" for i in range(6)]))
for v in E.VIEWS:
    np.save(extra / f"train_{v}.npy", np.stack([scan() for _ in range(6)]))
rows, digest = np.array([3, 0, 4, 5, 1]), hashlib.sha256((extra / "train_ids.npy").read_bytes()).hexdigest()
np.savez(A / "stage425/people.npz", rows=rows, study=np.array([0, 0, 1, 1, 0]), who_file=digest)


def voxels(edge):
    """How many 1 mm voxels of each box lie in each cell."""
    n = 192 // edge
    cell = np.arange(n**3).reshape(n, n, n).repeat(edge, 0).repeat(edge, 1).repeat(edge, 2)
    return sparse.coo_matrix((np.ones(on.sum()), (box[on], cell[on])), (len(size), n**3)).tocsr()


COUNT = {"p4": voxels(4), "p8": voxels(8)}


def slow(net, x):
    """One scan's four sets, the slow way."""
    kept, hooks = {}, []
    for i in (3, 5, 10):
        hooks.append(net[i].register_forward_hook(lambda m, a, out, i=i: kept.__setitem__(i, out.clone())))
    with torch.no_grad():
        code = net(torch.from_numpy(x.astype(np.float32))[None, None])[0].numpy()
    for h in hooks:
        h.remove()
    out = {"code": code, "last": kept[10].flatten().numpy()}
    for k, i, edge in (("p4", 3, 4), ("p8", 5, 8)):
        m = kept[i][0].numpy()
        out[k] = (COUNT[k] @ m.reshape(len(m), -1).T / size[:, None]).ravel()
    return out


everyone = {v: np.concatenate([np.load(A / f"bank_n4_192/{s}_{v}.npy") for s in sizes]) for v in E.VIEWS}
new = {v: np.load(extra / f"train_{v}.npy") for v in E.VIEWS}
want = {}
for n in E.NETS:
    kind, seed = n[0], int(n[1:])
    if kind == "u":
        weights = W.start(seed)
    else:
        torch.manual_seed(seed + 7 * (kind == "a"))
        weights = [W.network().state_dict() for _ in range(2)]
        run = A / "runs" / W.RUN.format({"c": "aeenc", "a": "aerecon"}[kind], seed)
        run.mkdir()
        torch.save({"step": 20000, "model": {f"{p}{k}": x for p, w in zip(("encoder.net.", "encoder_v1.net."), weights) for k, x in w.items()}}, run / "model_20000.pt")
    nets = [W.network() for _ in range(2)]
    for net, w in zip(nets, weights):
        net.load_state_dict(w)
    full = lambda pictures, at: {k: np.stack([np.stack([x[k] for x in side]) for side in [[slow(net, pictures[v][i]) for i in at] for net, v in zip(nets, E.VIEWS)]]) for k in ("code", "last", "p4", "p8")}
    np.savez(A / f"stage406/{E.OLD[kind]}{seed}.npz", **full(everyone, range(7)))
    want[n] = full(new, rows)
    if kind != "u":
        back = np.array([1, 2, 0, 4, 3])  # saved in another order
        np.savez(A / f"stage425/codes/{n}.npz", code=want[n]["code"][:, back], rows=rows[back])


def go(name):
    p = subprocess.run([sys.executable, E.__file__, "--adni", str(A), "--out", str(T / name)], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


code, said = go("good")
print(said[-400:])
assert code == 0 and said.endswith("EXPORT COMPLETE")
far = 0
for n in E.NETS:
    with np.load(T / f"good/layers/{n}.npz") as d:
        assert np.array_equal(d["rows"], rows) and d["p8"].shape == (2, 5, 16384) and d["p4"].shape == (2, 5, 8192)
        far = max(far, *(float((np.abs(d[k] - want[n][k]) / want[n][k].std()).max()) for k in want[n]))
assert far < 1e-3, far
print(f"PASS: every layer of the right people, scans and networks ({far:.0e})")


def broken(name, path, change, word):
    keep = path.read_bytes()
    change()
    code, said = go(name)
    path.write_bytes(keep)
    assert code != 0 and f"{word}" in said and not (T / name / "layers/c2.npz").exists(), (name, said[-300:])
    print("PASS: stops,", said.splitlines()[-1][:160])


f = A / "stage406/ae1.npz"


def moved():
    d = dict(np.load(f))
    d["p8"] = d["p8"][:, :, ::-1]
    np.savez(f, **d)


broken("boxes", f, moved, "STOP: E3")
g = extra / "train_ids.npy"
broken("people", g, lambda: np.save(g, np.array([f"SABRE/sub-{i}/ses-1" for i in (1, 0, 2, 3, 4, 5)])), "STOP: E2")
h = A / "stage425/codes/c2.npz"
broken("codes", h, lambda: np.savez(h, code=np.load(h)["code"][::-1], rows=rows[[1, 2, 0, 4, 3]]), "STOP: E4")

print("ALL TESTS PASS")
