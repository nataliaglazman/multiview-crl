"""Stage 472: the export on a made-up cluster folder (random networks, noise pictures), and that a wrong network, a missing parcel and a wrong step stop it. No real data. From stage 425's test.   python test_export472.py NEW_FOLDER"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import export425 as E
import export472 as X
import one367
import window330 as W

T = Path(sys.argv[1])
A, r = T / "adni", np.random.default_rng(0)
torch.manual_seed(0)
for d in ("bank_n4_192", "stage276/extra192", "stage352/exports", "stage352/joined", "stage330", "runs"):
    (A / d).mkdir(parents=True)
g = np.stack(np.meshgrid(*[np.arange(192) - 95.5] * 3, indexing="ij"))
brain = (g[0] / 70) ** 2 + (g[1] / 88) ** 2 + (g[2] / 72) ** 2 < 1


def scan():
    x = r.normal(size=(12, 12, 12)).repeat(16, 0).repeat(16, 1).repeat(16, 2) + .3 * r.normal(size=brain.shape)
    return np.where(brain, (x - x[brain].mean()) / x[brain].std(), 0).astype(np.float16)


people = {"train": 2, "val": 2, "test": 3}
for s, n in people.items():
    np.save(A / f"bank_n4_192/{s}_ids.npy", np.array([f"{s}{i}" for i in range(n)], dtype=object))
    for v in E.VIEWS:
        np.save(A / f"bank_n4_192/{s}_{v}.npy", np.stack([scan() for _ in range(n)]))
ids = ["SABRE/sub-A/ses-1", "ADNI_MRI/sub-B/ses-1", "POPPY/sub-C/ses-1", "EPAD/sub-D/ses-2", "PREVENTAD/sub-E/ses-1", "SABRE/sub-F/ses-1"]
np.save(A / "stage276/extra192/train_ids.npy", np.array(ids))
for v in E.VIEWS:
    np.save(A / f"stage276/extra192/train_{v}.npy", np.stack([scan() for _ in ids]))
np.save(A / "stage276/extra_keep.npy", np.array([0, 1, 2, 3, 4]))
stops = {q: 20000 if q == "g06" else int(r.integers(4, 10)) * 2000 for q in E.REGIONS}
(A / "stage330/joined.json").write_text(json.dumps({"F16_s42": {"stops": stops, "missing": []}}))


class Out:
    adni = A


made = {}
for c in X.CODES:
    codes = {s: [] for s in people}
    for run, step, q in X.runs_of(Out, c):
        if (q, step) not in made:
            nets = [one367.network() for _ in range(2)]
            (A / "runs" / run).mkdir(exist_ok=True)
            (A / "runs" / run / "report.json").write_text(json.dumps({"args": {"bank": "somewhere/bank_n4_192", "seed": "42", "recon_only": "True", "out": f"somewhere/{run}"}}))
            torch.save({"step": step, "model": {f"{p}{k}": x for p, net in zip(("encoder.net.", "encoder_v1.net."), nets) for k, x in net.state_dict().items()} | {"decoder.x": torch.zeros(1)}}, A / "runs" / run / f"model_{step:05d}.pt")
            at = np.argwhere(W.region_mask(16, q)[1])
            i, j, k = at.T
            shift = (96 - (at.max(0) - at.min(0) + 1)) // 2 - at.min(0)
            made[q, step] = {}
            for s in people:
                both = []
                for net, v in zip(nets, E.VIEWS):
                    z = np.zeros((people[s], 1, 96, 96, 96), np.float32)
                    z[:, 0, i + shift[0], j + shift[1], k + shift[2]] = np.load(A / f"bank_n4_192/{s}_{v}.npy")[:, i, j, k]  # voxel by voxel, not by box
                    with torch.no_grad():
                        both.append(torch.cat([net(b[None]) for b in torch.from_numpy(z)]).numpy())
                made[q, step][s] = np.stack(both)
        for s in people:
            codes[s].append(made[q, step][s])
        if c == "h42":
            np.savez(A / f"stage352/exports/{run}_step20000.npz", **{f"code_{s}": made[q, step][s] for s in people}, **{f"ids_{s}": np.array([f"{s}{i}" for i in range(n)]) for s, n in people.items()})
    if c == "d42":
        np.savez(A / "stage352/joined/Ap_s42.npz", **{f"code_{s}": np.concatenate(x, 2) for s, x in codes.items()}, **{f"ids_{s}": np.array([f"{s}{i}" for i in range(n)]) for s, n in people.items()})


def go(name):
    p = subprocess.run([sys.executable, X.__file__, "--adni", str(A), "--out", str(T / name)], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


code, said = go("good")
print(said[-500:])
assert code == 0 and said.endswith("EXPORT COMPLETE")
got = {c: np.load(T / f"good/codes/{c}.npz") for c in X.CODES}
for c, d in got.items():
    assert d["code"].shape == (2, 4, 512) and list(d["rows"]) == [0, 2, 3, 4] and list(d["study"]) == [0, 3, 1, 2]
same = [np.array_equal(got["d42"]["code"][:, :, 32 * i : 32 * i + 32], got["h42"]["code"][:, :, 32 * i : 32 * i + 32]) for i in range(16)]
assert same == [stops[q] == 20000 for q in E.REGIONS]
print("PASS: the right people, scans, parcels and steps")


def broken(name, path, change, word):
    keep = path.read_bytes()
    change(path)
    code, said = go(name)
    path.write_bytes(keep)
    assert code != 0 and word in said and not list((T / name).glob("codes/*.npz")), (name, said[-300:])
    print("PASS: stops,", said.splitlines()[-1][:170])


def edit(f):
    def change(path):
        s = torch.load(path)
        f(s)
        torch.save(s, path)
    return change


run, step, _ = X.runs_of(Out, "d42")[3]
far, far_step, _ = X.runs_of(Out, "d42")[4]
f = A / "runs" / run / f"model_{step:05d}.pt"
args = json.loads((A / "runs" / run / "report.json").read_text())["args"]
report = lambda **x: lambda p: p.write_text(json.dumps({"args": args | x}))
broken("contrastive", A / "runs" / run / "report.json", report(recon_only="False"), "STOP: E1")
broken("other_name", A / "runs" / run / "report.json", report(out="somewhere/another"), "STOP: E1")
broken("missing", f, lambda p: p.unlink(), "STOP: E1")
broken("wrong_step", f, edit(lambda s: s.update(step=step - 2000)), "STOP: E1")
broken("other_parcel", f, lambda p: p.write_bytes((A / "runs" / far / f"model_{far_step:05d}.pt").read_bytes()) if step == far_step else edit(lambda s: s.update(model=torch.load(A / "runs" / far / f"model_{far_step:05d}.pt")["model"]))(p), "STOP: E3")
print("TRIAL 472 export END")
