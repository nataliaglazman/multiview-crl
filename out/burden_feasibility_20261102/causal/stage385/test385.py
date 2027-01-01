"""Checks of train385.py on the CPU with a small cut of the bank: (1) with no moves it is ae_bank.py exactly; (2) the encoder sees moved scans, each person and
scan type its own move, the residual moved alike, and the decoders' targets are the unmoved scans; (3) a stopped and continued run ends as an unbroken one."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; D = H.parents[1]; sys.path[:0] = [str(H), str(D / "causal/stage123")]
import ae_bank as A, train385 as T5, warm
torch.set_num_threads(4)
B = D / "bank_causal_nofield_fixedpos"; W = Path(tempfile.mkdtemp(dir=sys.argv[1])); cut = W / "bank"; cut.mkdir()
for f in B.glob("*.npy"):
    s = f.name.split("_")[0]; x = np.load(f, mmap_mode="r"); np.save(cut / f.name, np.array(x[:{"train": 300 if "flair.npy" in f.name else 12, "val": 4, "test": 4}[s]] if s in ("train", "val", "test") else x))
def go(script, run, *extra, steps=6): 
    p = subprocess.run([sys.executable, str(script), str(cut), str(W / run), str(steps), "3", "--content-units", "10", "--seed", "66", "--batch", "2", "--device", "cpu", *extra], capture_output=True, text=True); assert p.returncode == 0, p.stdout + p.stderr; return p.stdout
def same(a, b):
    x, y = (torch.load(W / r / "model.pt", weights_only=False) for r in (a, b)); n = 0
    for k in ("model", "pool", "decoders"):
        for q in x[k]: assert torch.equal(x[k][q], y[k][q]), (k, q); n += 1
    h = [json.loads((W / r / "report.json").read_text())["history"] for r in (a, b)]; assert h[0] == h[1]; return n
go(D / "causal/stage123/ae_bank.py", "old"); go(H / "train385.py", "none", "--jitter", "0", "--rotate", "0")
print("1. no moves: equal to ae_bank.py in", same("old", "none"), "tensors and every logged loss")
seen = {}
bank = warm.Bank(cut, "train", "t1_04", residual=True); x = bank.images(np.array([1, 5, 7]), "cpu"); keep = x.clone()
_, model, pool = A.build(cut, 10, 66); dec = torch.nn.ModuleList([A.Decoder(10) for _ in range(2)])
real, w = model._encode, A.weighted
def enc(v, *a): seen["input"] = v.detach().clone(); return real(v, *a)
def wt(r, t): seen.setdefault("targets", []).append(t.detach().clone()); return w(r, t)
model._encode, A.weighted = enc, wt
T5.shifted_reconstruction(model, pool, dec, x, 10, 2.0, 3.0, np.random.default_rng(67)); A.weighted = w
want = warm.jitter(keep, 2.0, 3.0, np.random.default_rng(67))
assert torch.equal(torch.cat(seen["targets"]), keep[:, :1]) and torch.equal(x, keep) and torch.equal(seen["input"], want) and seen["input"].shape[1] == 2
ch = ((seen["input"] - keep) ** 2).mean((2, 3, 4)); assert (ch > 0).all()
twin = warm.jitter(torch.cat([keep[:1]] * 6), 2.0, 3.0, np.random.default_rng(67)); assert all(not torch.equal(twin[0], twin[i]) for i in range(1, 6))
pair = warm.jitter(keep[:, :1].repeat(1, 2, 1, 1, 1), 2.0, 3.0, np.random.default_rng(67)); assert torch.equal(pair[:, 0], pair[:, 1])
print("2. encoder input = warm.jitter(scan, 2, 3); targets = the unmoved scans; six rows get six different moves; both channels move alike; mean squared change per row and channel", np.round(ch.numpy(), 4).tolist())
j = ("--jitter", "2", "--rotate", "3", "--resume-every", "2"); go(H / "train385.py", "whole", *j)
src = (H / "train385.py").read_text(); assert src.count('"history": report["history"]}, resume)\n') == 1
code = src.replace('"history": report["history"]}, resume)\n', '"history": report["history"]}, resume)\n            import os as o; o._exit(9) if step == 4 and state is None else None\n')
stop = "import sys; sys.argv = %r; src = open(%r).read(); exec(compile(%r, %r, 'exec'), {'__name__': '__main__', '__file__': %r})"
args = [str(H / "train385.py"), str(cut), str(W / "cont"), "6", "3", "--content-units", "10", "--seed", "66", "--batch", "2", "--device", "cpu", *j]
q = subprocess.run([sys.executable, "-c", stop % (args, args[0], code, args[0], args[0])], capture_output=True, text=True); assert q.returncode == 9, q.stderr
assert "resumed at step 4" in go(H / "train385.py", "cont", *j); print("3. stopped at step 4 and continued: equal to the unbroken run in", same("whole", "cont"), "tensors and every logged loss")
r = json.loads((W / "whole/report.json").read_text())["args"]; print("recorded:", r["jitter"], r["rotate"], r["objective"])
assert [h["loss"]["t1"] for h in json.loads((W / "whole/report.json").read_text())["history"]][-1] != [h["loss"]["t1"] for h in json.loads((W / "old/report.json").read_text())["history"]][-1]
print("ALL PASS"); shutil.rmtree(W)
