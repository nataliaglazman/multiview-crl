"""Stage 479: the export on a made-up cluster folder (random networks, noise pictures), and that its checks stop it. No real data.   python trial479_export.py FOLDER
The saved ADNI codes are made one person at a time by the trainer's own FlatEncoder; the cleaned codes (stage 418's) by another way of solving for the directions."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import warm
from scipy.linalg import eigh

import netlist as N
import style420 as S
import styleout418 as P

T = Path(sys.argv[1])
shutil.rmtree(T, ignore_errors=True)
A, r = T / "adni", np.random.default_rng(0)
torch.manual_seed(0)
for d in ("bank_n4_96", "bank_n4_192", "stage246/extra/bank", "stage425", "stage384", "stage460/codes", "stage418style/style_run/style", "runs", *{w["saved"] for w in N.CODED.values()}):
    (A / d).mkdir(parents=True, exist_ok=True)
g = np.stack(np.meshgrid(*[np.arange(96) - 47.5] * 3, indexing="ij"))
brain = (g[0] / 35) ** 2 + (g[1] / 44) ** 2 + (g[2] / 36) ** 2 < 1


def person():
    x = r.normal(size=(12,) * 3).repeat(8, 0).repeat(8, 1).repeat(8, 2) + .3 * r.normal(size=brain.shape)
    return np.where(brain, (x - x[brain].mean()) / x[brain].std(), 0).astype(np.float16)


people = {"train": 40, "val": 3, "test": 3}
for s, n in people.items():
    for b in ("bank_n4_96", "bank_n4_192"):
        np.save(A / f"{b}/{s}_ids.npy", np.array([f"{s}{i}" for i in range(n)], dtype=object))
    for v in N.VIEWS:
        np.save(A / f"bank_n4_96/{s}_{v}.npy", np.stack([person() for _ in range(n)]))
everyone = np.array([f"{s}{i}" for s, n in people.items() for i in range(n)])
np.save(A / "stage384/ids.npy", everyone)
ids = np.array(["SABRE/sub-A/ses-1", "ADNI_MRI/sub-B/ses-1", "POPPY/sub-A/ses-1",   # two studies use the same number: two people
                 "EPAD/sub-D/ses-2", "PREVENTAD/sub-E/ses-1", "SABRE/sub-F/ses-1"])
np.save(A / "stage246/extra/bank/train_ids.npy", ids)
for v in N.VIEWS:
    np.save(A / f"stage246/extra/bank/train_{v}.npy", np.stack([person() for _ in ids]))
who_file = hashlib.sha256((A / "stage246/extra/bank/train_ids.npy").read_bytes()).hexdigest()
rows, study = np.array([4, 0, 3, 2]), np.array([2, 0, 1, 3])
np.savez(A / "stage425/people.npz", rows=rows, study=study, who_file=who_file)
REAL = {"l": ("1.0", "False"), "a": ("1.0", "True"), "p": (None, "False"), "o": ("own scan, weight 4.0", "False"), "s": ("4.0", "False")}
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
one = lambda net, x: np.stack([net(torch.from_numpy(np.asarray(y, np.float32))[None, None].cuda()).flatten().detach().cpu().numpy() for y in x])   # one scan at a time
want, changed = {}, {}
for c, w in N.CODED.items():
    nets = [warm.FlatEncoder(1, 96, 512).eval().cuda() for _ in range(2)]
    (A / "runs" / w["run"]).mkdir()
    small, recon = REAL[c[0]]
    (A / "runs" / w["run"] / "report.json").write_text(json.dumps({"args": {"bank": "x/adni/bank_n4_96", "seed": w["seed"], "steps": "20000", "recon_only": recon, **({} if small is None else {"small_matches": small})}}))
    torch.save({"step": 20000, "model": {f"{p}{k}": x for p, net in zip(("encoder.", "encoder_v1."), nets) for k, x in net.state_dict().items()}}, A / "runs" / w["run"] / "model_20000.pt")
    code = {s: np.stack([one(net, np.load(A / f"bank_n4_96/{s}_{v}.npy")) for net, v in zip(nets, N.VIEWS)]) for s in people}
    np.savez(A / w["saved"] / f"{w['run']}_step20000.npz", **{f"code_{s}": x for s, x in code.items()}, **{f"ids_{s}": np.array([f"{s}{i}" for i in range(n)]) for s, n in people.items()})
    fresh = np.stack([one(net, np.load(A / f"stage246/extra/bank/train_{v}.npy")) for net, v in zip(nets, N.VIEWS)])
    if c[0] in N.SAVED:
        order = np.array([5, 4, 3, 2, 0])
        np.savez(A / f"stage460/codes/{c}.npz", rows=order, code=fresh[:, order])
    old, clean = np.concatenate([code[s] for s in people], 1).astype(np.float64), []
    at, keep = np.sort(np.random.default_rng(0).choice(people["train"], min(500, people["train"]), replace=False)), []
    for v, view in enumerate(N.VIEWS):   # the directions once more: one symmetric-definite problem, changed scans made block by block with stage 418's random numbers
        if view not in changed:   # the same for every network
            rng, bank, changed[view] = np.random.default_rng([418, 31, v]), np.load(A / f"bank_n4_96/train_{view}.npy"), []
            for m in range(3):
                for i in range(0, len(at), 32):
                    x = torch.from_numpy(bank[at[i:i + 32]].astype(np.float32))[:, None]
                    changed[view].append(warm.jitter(S.curve(x, np.exp(rng.uniform(-.3, .3, len(x)))), 1.5, 3.0, rng)[:, 0].numpy())
        copies = [one(nets[v], x) for x in changed[view]]
        mean, sd = old[v][:people["train"]].mean(0), old[v][:people["train"]].std(0) + 1e-12
        q, b = ((np.concatenate(copies) - mean) / sd).reshape(3, len(at), 512), (old[v][:people["train"]] - mean) / sd
        q = (q - q.mean(0)).reshape(-1, 512)
        between = np.cov(b.T)
        between += .001 * np.trace(between) / 512 * np.eye(512)
        lam, vec = eigh(q.T @ q / (2 * len(at)), between)
        vec = vec[:, lam > 1]
        keep.append((mean, sd, np.eye(512) - vec @ vec.T @ between, vec.shape[1]))
        clean.append(((old[v] - mean) / sd) @ keep[-1][2])
    if c[0] in "lp" or c == "a42":
        np.savez(A / f"stage418style/style_run/style/{'q' if c[0] == 'l' else 'c' if c[0] == 'p' else 'r'}{c[1:]}x.npz", clean=np.stack(clean).astype(np.float32))
    want[c] = fresh[:, rows], np.stack([((fresh[v, rows] - m) / s) @ k for v, (m, s, k, _) in enumerate(keep)]), [k[3] for k in keep]
print("made; directions taken out", {c: x[2] for c, x in want.items() if c.endswith("42")}, flush=True)


def go(name, *more):
    p = subprocess.run([sys.executable, str(Path(N.__file__).parent / "export479.py"), "--adni", str(A), "--out", str(T / name), *more], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


code, said = go("good")
print(said[-1500:])
assert code == 0 and said.endswith("EXPORT COMPLETE")
after = {b: a for a, b in N.AFTER.items()}
with np.load(T / "good/changed/truth.npz") as d:
    assert d["curve"].shape == (2, 4) and d["moved"].shape == (2, 4, 6) and np.abs(d["curve"]).max() <= .3 and np.abs(d["moved"][..., :3]).max() <= 3 and np.abs(d["moved"][..., 3:]).max() <= 1.5
worst = 0.
for c, (as_is, cleaned, taken) in want.items():
    for name, y in ((c, as_is), (after[c[0]] + c[1:], cleaned)):
        spread = y.std(1).mean()   # these random networks' units vary by .002 only
        with np.load(T / f"good/changed/{name}.npz") as d:
            assert np.array_equal(d["rows"], rows) and np.array_equal(d["study"], study) and np.abs(d["clean"] - y).max() < .01 * spread, (name, np.abs(d["clean"] - y).max(), spread)
            assert min(np.abs(d[h] - d["clean"]).max() for h in ("curve", "moved")) > .1 * spread, (name, spread)
            worst = max(worst, np.abs(d["clean"] - y).max() / spread)
        if name[0] not in N.SAVED:
            with np.load(T / f"good/codes/{name}.npz") as d, np.load(T / f"good/changed/{name}.npz") as e:
                assert np.array_equal(d["code"], e["clean"])
print("PASS: codes and cleaned codes of the right people, scans and networks, all", len(want), f"; at most {worst:.1e} of a unit's spread away")


def broken(name, path, change, word):
    keep = path.read_bytes()
    change()
    code, said = go(name)
    path.write_bytes(keep)
    assert code != 0 and f"STOP: {word}" in said and not list((T / name).glob("codes/*.npz")), (name, said[-300:])
    print(f"PASS: {name} stops,", said.splitlines()[-1][:150], flush=True)


run = lambda c: A / "runs" / N.CODED[c]["run"]
style = A / "stage418style/style_run/style/q1x.npz"
broken("another way of taking the change out", style, lambda: np.savez(style, clean=np.load(style)["clean"] + .002), "E4")
broken("the weights of another copy", run("a2") / "model_20000.pt", lambda: shutil.copy(run("a1") / "model_20000.pt", run("a2") / "model_20000.pt"), "E3")
listed = A / "stage246/extra/bank/train_ids.npy"


def others(at, name):
    """Another list of people, and stage 425's file made for it."""
    new = ids.copy().astype("<U40")
    new[at] = name
    np.save(listed, new)
    np.savez(A / "stage425/people.npz", rows=rows, study=study, who_file=hashlib.sha256(listed.read_bytes()).hexdigest())


was, who_was = listed.read_bytes(), (A / "stage425/people.npz").read_bytes()
for name, at, person in (("the same person twice", 0, "EPAD/sub-D/ses-1"), ("a person of the ADNI set", 2, "POPPY/sub-train3/ses-1")):
    keep = study.copy()
    study[rows == at] = N.STUDIES.index(person.split("/")[0])
    broken(name, listed, lambda: others(at, person), "E2")
    study[:] = keep
    (A / "stage425/people.npz").write_bytes(who_was)
assert listed.read_bytes() == was
saved = A / "stage460/codes/o1.npz"
broken("scans of other rows", saved, lambda: np.savez(saved, rows=np.array([5, 4, 3, 2, 0]), code=np.load(saved)["code"][:, ::-1]), "E5")
print("ALL PASS")
