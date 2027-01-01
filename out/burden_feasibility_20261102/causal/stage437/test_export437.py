"""Stage 437: the export on a made-up cluster folder (random networks, noise pictures, 96 voxels), and that its checks stop it. No real data.   python test_export437.py FOLDER"""
import shutil
import subprocess
import sys
from pathlib import Path

import export432 as E
import export437 as N
import numpy as np
import torch
import warm

T = Path(sys.argv[1])
shutil.rmtree(T, ignore_errors=True)
A, O, r, STEPS = T / "adni", T / "adni/stage437", np.random.default_rng(0), 20
for d in ("bank_n4_96", "stage384", "stage212", "stage404/exports", "stage404/runs", "stage437"):
    (A / d).mkdir(parents=True)
shutil.copy(Path(__file__).parents[1] / "stage212/run/parcels212.npz", A / "stage212/parcels212.npz")
box = np.load(A / "stage212/parcels212.npz")["GEO256"]
sizes, scans, ids, want = {"train": 5, "val": 4, "test": 3}, {}, {}, {}
for s, n in sizes.items():
    ids[s] = np.array([f"{s}{i}" for i in range(n)])
    np.save(A / f"bank_n4_96/{s}_ids.npy", ids[s])
    for v in E.VIEWS:
        scans[s, v] = (r.normal(size=(n, 12, 12, 12)).repeat(8, 1).repeat(8, 2).repeat(8, 3) * (box >= 0)).astype(np.float16)
        np.save(A / f"bank_n4_96/{s}_{v}.npy", scans[s, v])
np.save(A / "stage384/ids.npy", np.concatenate(list(ids.values())))
for s in E.SEEDS:
    folder = A / "stage404/runs" / N.RUN.format(s)
    folder.mkdir()
    torch.manual_seed(s)
    nets = [warm.FlatEncoder(1, 96, 512).net for _ in range(2)]
    torch.save({"step": STEPS, "model": {f"{p}{q}": w for p, n in zip(("encoder.net.", "encoder_v1.net."), nets) for q, w in n.state_dict().items()}}, folder / f"model_{STEPS:05d}.pt")
    code, inner = [], []
    for net, v in zip(nets, E.VIEWS):  # the slow way: a hook, maps spread over 2 mm voxels
        x, kept = torch.from_numpy(np.concatenate([scans[q, v] for q in sizes]).astype(np.float32))[:, None], []
        h = net[3].register_forward_hook(lambda m, a, out: kept.append(out.clone()))
        with torch.no_grad():
            code.append(np.concatenate([net(y[None]).numpy() for y in x]))
        h.remove()
        maps = torch.cat(kept).numpy().repeat(4, 2).repeat(4, 3).repeat(4, 4)
        inner.append(np.stack([maps[:, :, box == b].mean(2) for b in range(256)], 1).reshape(len(x), -1))
    code, want[f"n{s}"] = np.stack(code), np.stack(inner)
    np.savez(A / "stage404/exports" / f"{N.RUN.format(s)}_step{STEPS:05d}.npz", code_train=code[:, :5], code_val=code[:, 5:9], code_test=code[:, 9:], **{f"ids_{q}": i for q, i in ids.items()})


def go():
    p = subprocess.run([sys.executable, N.__file__, "--adni", str(A), "--out", str(O), "--jobs", "2", "--steps", str(STEPS)], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


code, said = go()
assert code == 0 and said.endswith("EXPORT COMPLETE") and said.count("saved code within") == 3, said[-600:]
far = max(float((np.abs(np.load(O / f"{n}.npz")["p8"] - w) / w.std()).max()) for n, w in want.items())
assert far < 1e-3 and np.load(O / "n1.npz")["p8"].shape == (2, 12, 8192), far
print(f"PASS: three networks, box averages equal a direct sum over voxels ({far:.0e}), saved codes come back")
a, b = (A / "stage404/runs" / N.RUN.format(s) / f"model_{STEPS:05d}.pt" for s in (42, 1))
keep = a.read_bytes()
(O / "n42.npz").unlink()
shutil.copy(b, a)
code, said = go()
assert code != 0 and "saved code only within" in said and not (O / "n42.npz").exists(), said[-500:]
print("PASS: another copy's network stops it")
s = torch.load(b)
torch.save({**s, "step": 10}, a)
code, said = go()
assert code != 0 and "a checkpoint of step 10" in said, said[-500:]
a.write_bytes(keep)
print("PASS: another step stops it\nALL TESTS PASS")
