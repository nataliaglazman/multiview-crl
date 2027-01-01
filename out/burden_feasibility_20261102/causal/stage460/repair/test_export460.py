"""Stage 460: the export on a made-up cluster folder (random networks, noise pictures), and that its checks stop it. No real data.   python test_export460.py FOLDER
The saved ADNI codes are made another way: by the trainer's own FlatEncoder (stage 313's warm.py), one person at a time."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import warm

import export460 as E
import nets460 as N

T = Path(sys.argv[1])
shutil.rmtree(T, ignore_errors=True)
A, r = T / "adni", np.random.default_rng(0)
torch.manual_seed(0)
for d in ("bank_n4_192", "bank_n4_96", "stage276/extra192", "stage246/extra/bank", "stage425", "runs", "stage404/runs", *(v[5] for v in N.NEW.values())):
    (A / d).mkdir(parents=True, exist_ok=True)
g = np.stack(np.meshgrid(*[np.arange(192) - 95.5] * 3, indexing="ij"))
brain = (g[0] / 70) ** 2 + (g[1] / 88) ** 2 + (g[2] / 72) ** 2 < 1
small = brain.reshape(96, 2, 96, 2, 96, 2).mean((1, 3, 5)) >= .5
norm = lambda x, on: np.where(on, (x - x[on].mean()) / x[on].std(), 0).astype(np.float16)


def person():
    """{edge: scan} of one scan type: the 2 mm scan is made from the 1 mm one, with its own noise."""
    x = r.normal(size=(12, 12, 12)).repeat(16, 0).repeat(16, 1).repeat(16, 2) + .3 * r.normal(size=brain.shape)
    return {192: norm(x, brain), 96: norm(x.reshape(96, 2, 96, 2, 96, 2).mean((1, 3, 5)) + .3 * r.normal(size=small.shape), small)}


people = {"train": 2, "val": 2, "test": 3}
for s, n in people.items():
    for v in N.VIEWS:
        made = [person() for _ in range(n)]
        for e in N.BANK:
            np.save(A / f"{N.BANK[e][0]}/{s}_ids.npy", np.array([f"{s}{i}" for i in range(n)], dtype=object))
            np.save(A / f"{N.BANK[e][0]}/{s}_{v}.npy", np.stack([x[e] for x in made]))
ids = ["SABRE/sub-A/ses-1", "ADNI_MRI/sub-B/ses-1", "POPPY/sub-C/ses-1", "EPAD/sub-D/ses-2", "PREVENTAD/sub-E/ses-1", "SABRE/sub-F/ses-1"]
for v in N.VIEWS:
    made = [person() for _ in ids]
    for e in N.BANK:
        np.save(A / f"{N.BANK[e][1]}/train_ids.npy", np.array(ids))
        np.save(A / f"{N.BANK[e][1]}/train_{v}.npy", np.stack([x[e] for x in made]))
np.save(A / "stage276/extra_keep.npy", np.array([0, 1, 2, 3, 4]))
E_ids = (A / "stage276/extra192/train_ids.npy").read_bytes()
np.savez(A / "stage425/people.npz", rows=np.array([0, 3, 4]), who_file=__import__("hashlib").sha256(E_ids).hexdigest())
dev = "cuda" if torch.cuda.is_available() else "cpu"
REAL = json.loads((Path(__file__).parent / "reports460.json").read_text())  # what the 24 real reports say in the settings that E1 compares, read by check460.py
want = {}
for c in N.CODES:
    _, edge, run, step, runs, saved, recon, sm = N.NEW[c[0]]
    run = run.format(c[1:])
    nets = [warm.FlatEncoder(1, edge, 512, edge == 192).to(dev).eval() for _ in range(2)]
    (A / runs / run).mkdir()
    args = REAL[c] | {"bank": f"somewhere/{REAL[c]['bank']}"}
    (A / runs / run / "report.json").write_text(json.dumps({"args": args, "history": []}))
    torch.save({"step": step, "model": {f"{p}{k}": x.cpu() for p, net in zip(("encoder.", "encoder_v1."), nets) for k, x in net.state_dict().items()}}, A / runs / run / f"model_{step:05d}.pt")
    one = lambda net, path, at: np.stack([net(torch.from_numpy(x.astype(np.float32))[None, None].to(dev)).flatten().detach().cpu().numpy() for x in np.load(path)[at]])
    np.savez(A / saved / f"{run}_step{step:05d}.npz", **{f"code_{s}": np.stack([one(net, A / f"{N.BANK[edge][0]}/{s}_{v}.npy", slice(None)) for net, v in zip(nets, N.VIEWS)]) for s in people}, **{f"ids_{s}": np.array([f"{s}{i}" for i in range(n)]) for s, n in people.items()})
    want[c] = np.stack([one(net, A / f"{N.BANK[edge][1]}/train_{v}.npy", [0, 2, 3, 4]) for net, v in zip(nets, N.VIEWS)])


def go(name, *more):
    p = subprocess.run([sys.executable, E.__file__, "--adni", str(A), "--out", str(T / name), *more], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


code, said = go("good")
print(said[-900:])
assert code == 0 and said.endswith("EXPORT COMPLETE")
for c in N.CODES:
    with np.load(T / f"good/codes/{c}.npz") as d:
        assert d["code"].shape == (2, 4, 512) and list(d["rows"]) == [0, 2, 3, 4] and list(d["study"]) == [0, 3, 1, 2]
        assert np.abs(d["code"] - want[c]).max() < 1e-4, c
print("PASS: codes of the right people, scans and networks, all 24")

# a restart keeps what is finished and makes only the rest
before = {c: (T / f"good/codes/{c}.npz").stat().st_mtime_ns for c in N.CODES}
for c in ("u2", "b1"):
    (T / f"good/codes/{c}.npz").unlink()
code, said = go("good")
assert code == 0 and "22 networks finished" in said and said.count("\nsaved ") == 2, said
for c in N.CODES:
    f = T / f"good/codes/{c}.npz"
    assert (f.stat().st_mtime_ns == before[c]) == (c not in ("u2", "b1"))
    with np.load(f) as d:
        assert np.abs(d["code"] - want[c]).max() < 1e-4
print("PASS: a restart keeps the 22 finished networks and makes the other two")
shutil.copy(T / "good/codes/o1.npz", T / "good/codes/e1.npz")
code, said = go("good")
assert code != 0 and "STOP: E2: the finished file of e1" in said
print("PASS: a finished file of another network stops,", said.splitlines()[-1][:120])
shutil.rmtree(T / "good")
(T / "late/seconds").mkdir(parents=True)
(T / "late/seconds/1_1").write_text("3590")
code, said = go("late", "--limit", "3591")
assert code != 0 and "time limit" in said
print("PASS: the time of earlier starts counts,", said.splitlines()[-1][:120])


def broken(name, path, change, word):
    keep = path.read_bytes() if path.is_file() else None
    change()
    code, said = go(name)
    if keep is not None:
        path.write_bytes(keep)
    assert code != 0 and f"STOP: {word}" in said, (name, said[-300:])
    assert not list((T / name).glob("codes/*.npz")), name
    shutil.rmtree(T / name)
    print(f"PASS: {name} stops,", said.splitlines()[-1][:150])


folder = lambda c: A / N.NEW[c[0]][4] / N.NEW[c[0]][2].format(c[1:])
model = lambda c: folder(c) / f"model_{N.NEW[c[0]][3]:05d}.pt"
folder("s1").rename(folder("s1").with_name("elsewhere"))
broken("a network that is not there", A / "nothing", lambda: None, "E1")
folder("s1").with_name("elsewhere").rename(folder("s1"))


def told(c, **new):
    f = folder(c) / "report.json"
    x = json.loads(f.read_text())
    x["args"] |= new
    f.write_text(json.dumps(x))


broken("another network under the name", folder("o1") / "report.json", lambda: shutil.copy(folder("e1") / "report.json", folder("o1") / "report.json"), "E1")
broken("small matches of the other kind", folder("s2") / "report.json", lambda: told("s2", small_matches="own scan, second look, weight 4.0"), "E1")
broken("own-scan small matches of the other kind", folder("e2") / "report.json", lambda: told("e2", small_matches=REAL["b2"]["small_matches"]), "E1")
broken("small matches where none should be", folder("p2") / "report.json", lambda: told("p2", small_matches="4.0"), "E1")
broken("trained on the new people", folder("t1") / "report.json", lambda: told("t1", extra_bank="x/bank"), "E1")
broken("another seed", folder("u1") / "report.json", lambda: told("u1", seed="2"), "E1")


def later():
    s = torch.load(model("q1"))
    s["step"] = 18000
    torch.save(s, model("q1"))


broken("another step", model("q1"), later, "E1")
broken("a 2 mm network under a 1 mm name", model("b1"), lambda: shutil.copy(model("e1"), model("b1")), "E1")
broken("the weights of another copy", model("e2"), lambda: shutil.copy(model("e1"), model("e2")), "E3")


def swapped():
    s = torch.load(model("p1"))
    s["model"] = {(k.replace("encoder.", "encoder_v1.") if k.startswith("encoder.") else k.replace("encoder_v1.", "encoder.")): v for k, v in s["model"].items()}
    torch.save(s, model("p1"))


broken("T1 and FLAIR networks exchanged", model("p1"), swapped, "E3")
two, one = A / "stage246/extra/bank", A / "stage276/extra192"
broken("a 2 mm network given 1 mm scans", two / "train_t1.npy", lambda: shutil.copy(one / "train_t1.npy", two / "train_t1.npy"), "E4")
broken("a 2 mm network given ADNI's 1 mm scans", A / "bank_n4_96/test_t1.npy", lambda: shutil.copy(A / "bank_n4_192/test_t1.npy", A / "bank_n4_96/test_t1.npy"), "E4")
broken("another list at 2 mm", two / "train_ids.npy", lambda: np.save(two / "train_ids.npy", np.array(ids[::-1])), "E2")


def adni_person():
    for d in (one, two):
        np.save(d / "train_ids.npy", np.array(["SABRE/sub-train1/ses-1", *ids[1:]]))


broken("an ADNI person among them", one / "train_ids.npy", adni_person, "E2")
np.save(two / "train_ids.npy", np.array(ids))
broken("2 mm scans in another order", two / "train_flair.npy", lambda: np.save(two / "train_flair.npy", np.load(two / "train_flair.npy")[[2, 1, 0, 3, 4, 5]]), "E4")
broken("one scan twice", two / "train_flair.npy", lambda: shutil.copy(two / "train_t1.npy", two / "train_flair.npy"), "E4")
# a scale that is off is met only while a network's codes are made: that network is not saved
keep = (two / "train_flair.npy").read_bytes()
np.save(two / "train_flair.npy", np.load(two / "train_flair.npy") * np.float16(1.1))
code, said = go("scale")
(two / "train_flair.npy").write_bytes(keep)
assert code != 0 and "STOP: E4: the scans are scaled otherwise" in said and all(f.stem[0] == "b" for f in (T / "scale/codes").glob("*.npz"))
print("PASS: scans scaled otherwise stop, no 2 mm code is saved,", said.splitlines()[-1][:100])
print("ALL TESTS PASS")
