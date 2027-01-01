"""Stage 425: the export on a made-up cluster folder (random networks, noise pictures), and that its stop-checks stop. No real data. usage: python test_export425.py FOLDER
The saved codes are made another way: whole networks by the trainer's own warm.load_ae_run, regions by stage 330's window bank from cut files."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import export406 as W6
import export425 as E
import one367
import window330 as W

T = Path(sys.argv[1])
shutil.rmtree(T, ignore_errors=True)
A, r = T / "adni", np.random.default_rng(0)
torch.manual_seed(0)
for d in ("bank_n4_192", "stage276/extra192", "stage276/exports", "stage421/exports", "stage344/exports", "stage330/joined", "runs"):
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
stops = {s: {q: int(r.integers(4, 10)) * 2000 for q in E.REGIONS} for s in E.SEEDS}
(A / "stage330/joined.json").write_text(json.dumps({f"F16_s{s}": {"stops": x, "missing": []} for s, x in stops.items()}))


class Out:
    adni = A


boxes = {(q, s, v): None for q in E.REGIONS for s in people for v in E.VIEWS}
for q in E.REGIONS:
    mask = W.region_mask(16, q)[1]
    for s in people:
        for v in E.VIEWS:
            x = np.load(A / f"bank_n4_192/{s}_{v}.npy", mmap_mode="r")
            z = np.zeros((len(x), 1, 96, 96, 96), np.float32)
            at = np.argwhere(mask)
            low = at.min(0)
            shift = (96 - (at.max(0) - low + 1)) // 2 - low
            i, j, k = at.T
            z[:, 0, i + shift[0], j + shift[1], k + shift[2]] = np.asarray(x)[:, i, j, k]  # voxel by voxel, not by box
            boxes[q, s, v] = torch.from_numpy(z)
for c in E.CODES:
    codes = {s: [] for s in people}
    for run, step, q in E.runs_of(Out, c):
        nets = [W6.network() if q is None else one367.network() for _ in range(2)]
        (A / "runs" / run).mkdir()
        (A / "runs" / run / "report.json").write_text(json.dumps({"args": {"bank": "somewhere/bank_n4_192", "seed": c[1:]} | ({} if q else {"extra_bank": "None"})}))
        torch.save({"step": step, "model": {f"{p}{k}": x for p, net in zip(("encoder.net.", "encoder_v1.net."), nets) for k, x in net.state_dict().items()}}, A / "runs" / run / f"model_{step:05d}.pt")
        with torch.no_grad():
            for s in people:
                codes[s].append(np.stack([torch.cat([net(b[None]) for b in (torch.from_numpy(np.load(A / f"bank_n4_192/{s}_{v}.npy").astype(np.float32))[:, None] if q is None else boxes[q, s, v])]).numpy() for net, v in zip(nets, E.VIEWS)]))
    f = f"stage330/joined/F16_s{c[1:]}.npz" if c[0] == "r" else E.WHOLE[c[0]][2].format(E.runs_of(Out, c)[0][0])
    np.savez(A / f, **{f"code_{s}": np.concatenate(x, 2) for s, x in codes.items()}, **{f"ids_{s}": np.array([f"{s}{i}" for i in range(n)]) for s, n in people.items()})


def go(name):
    p = subprocess.run([sys.executable, E.__file__, "--adni", str(A), "--out", str(T / name)], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


code, said = go("good")
print(said[-700:])
assert code == 0 and said.endswith("EXPORT COMPLETE")
for c in E.CODES:
    with np.load(T / f"good/codes/{c}.npz") as d:
        assert d["code"].shape == (2, 4, 512) and list(d["rows"]) == [0, 2, 3, 4] and list(d["study"]) == [0, 3, 1, 2]
        if c == "n1":  # a person's own scan, put through the network alone
            state = torch.load(A / "runs" / E.runs_of(Out, c)[0][0] / "model_20000.pt")["model"]
            net = W6.network()
            net.load_state_dict({k.removeprefix("encoder_v1.net."): v for k, v in state.items() if k.startswith("encoder_v1.net.")})
            with torch.no_grad():
                one = net(torch.from_numpy(np.load(A / "stage276/extra192/train_flair.npy")[3].astype(np.float32))[None, None])[0].numpy()
            assert np.abs(one - d["code"][1, 2]).max() < 1e-4
print("PASS: codes of the right people, scans and networks")


def broken(name, path, change, word):
    keep = path.read_bytes()
    change()
    code, said = go(name)
    path.write_bytes(keep)
    assert code != 0 and f"STOP: {word}" in said, (name, said[-300:])
    assert not list((T / name).glob("codes/*.npz"))
    print("PASS: stops,", said.splitlines()[-1][:150])


run = A / "runs" / E.runs_of(Out, "c1")[0][0]
broken("other_people", run / "report.json", lambda: (run / "report.json").write_text(json.dumps({"args": {"bank": "x/bank_n4_192", "extra_bank": "x/extra192", "seed": "1"}})), "E1")


def later():
    s = torch.load(run / "model_20000.pt")
    s["step"] = 18000
    torch.save(s, run / "model_20000.pt")


broken("other_step", run / "model_20000.pt", later, "E1")
f = A / "stage276/extra192/train_ids.npy"
broken("adni_person", f, lambda: np.save(f, np.array(["SABRE/sub-train1/ses-1", *ids[1:]])), "E2")


def swapped():
    s = torch.load(run / "model_20000.pt")
    s["model"] = {(k.replace("encoder.", "encoder_v1.") if k.startswith("encoder.") else k.replace("encoder_v1.", "encoder.")): v for k, v in s["model"].items()}
    torch.save(s, run / "model_20000.pt")


broken("scans_swapped", run / "model_20000.pt", swapped, "E3")
f = A / "stage276/extra192/train_flair.npy"
broken("one_scan_twice", f, lambda: shutil.copy(A / "stage276/extra192/train_t1.npy", f), "E4")
print("ALL TESTS PASS")
