"""Stage 432: the export on a made-up cluster folder (random networks, noise pictures, 96 voxels), and that its checks stop it. No real data.   python test_export432.py FOLDER"""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import warm

import export432 as E

T = Path(sys.argv[1])
shutil.rmtree(T, ignore_errors=True)
A, O, r, STEPS = T / "adni", T / "adni/stage432", np.random.default_rng(0), 20
for d in ("bank_n4_96", "stage384", "stage212", "stage333/exports", "stage344/exports", "stage353/exports", "runs", "stage432"):
    (A / d).mkdir(parents=True)
shutil.copy(Path(__file__).parents[1] / "stage212/run/parcels212.npz", A / "stage212/parcels212.npz")
box = np.load(A / "stage212/parcels212.npz")["GEO256"]
sizes, scans, ids = {"train": 5, "val": 4, "test": 3}, {}, {}
for s, n in sizes.items():
    ids[s] = np.array([f"{s}{i}" for i in range(n)])
    np.save(A / f"bank_n4_96/{s}_ids.npy", ids[s])
    for v in E.VIEWS:
        scans[s, v] = (r.normal(size=(n, 12, 12, 12)).repeat(8, 1).repeat(8, 2).repeat(8, 3) * (box >= 0)).astype(np.float16)
        np.save(A / f"bank_n4_96/{s}_{v}.npy", scans[s, v])
np.save(A / "stage384/ids.npy", np.concatenate(list(ids.values())))


def through(nets):
    """Codes and the 8 mm layer's box means, the slow way: whole network with a hook, maps spread over 2 mm voxels."""
    code, inner = [], []
    for net, v in zip(nets, E.VIEWS):
        x, kept = torch.from_numpy(np.concatenate([scans[s, v] for s in sizes]).astype(np.float32))[:, None], []
        h = net[3].register_forward_hook(lambda m, a, out: kept.append(out.clone()))
        with torch.no_grad():
            code.append(np.concatenate([net(y[None]).numpy() for y in x]))
        h.remove()
        maps = torch.cat(kept).numpy().repeat(4, 2).repeat(4, 3).repeat(4, 4)
        inner.append(np.stack([maps[:, :, box == b].mean(2) for b in range(256)], 1).reshape(len(x), -1))
    return np.stack(code), np.stack(inner)


want = {}
for s in E.SEEDS:
    m = SimpleNamespace(encoder=None, encoder_v1=None)
    warm.ae_arm(m, s, 2, 96, 512), warm.cut_residual_channel(m)
    code, want[f"u{s}"] = through([m.encoder.net, m.encoder_v1.net])
    x, y = code[:, 5:9].astype(float)
    match = float(np.mean([abs(np.corrcoef(x[:, i], y[:, i])[0, 1]) for i in range(512)]))
    for k, (run, part) in E.RUNS.items():
        folder = A / "runs" / run.format(s)
        folder.mkdir(exist_ok=True)
        (folder / "report.json").write_text(json.dumps({"history": [{"step": 0, "heldout": {"cross_view_code_r": match}}]}))
        torch.manual_seed(100 * s + ord(k))
        nets = [warm.FlatEncoder(1, 96, 512).net for _ in range(2)]
        torch.save({"step": int(STEPS * part), "model": {f"{p}{q}": w for p, n in zip(("encoder.net.", "encoder_v1.net."), nets) for q, w in n.state_dict().items()}}, folder / f"model_{int(STEPS * part):05d}.pt")
        code, want[f"{k}{s}"] = through(nets)
        if k in E.SAVED:
            np.savez(A / E.SAVED[k] / "exports" / f"{run.format(s)}_step{int(STEPS * part):05d}.npz", code_train=code[:, :5], code_val=code[:, 5:9], code_test=code[:, 9:], **{f"ids_{q}": i for q, i in ids.items()})


def go():
    p = subprocess.run([sys.executable, E.__file__, "--adni", str(A), "--out", str(O), "--jobs", "2", "--steps", str(STEPS)], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


code, said = go()
assert code == 0 and said.endswith("EXPORT COMPLETE"), said[-600:]
far = max(float((np.abs(np.load(O / f"{n}.npz")["p8"] - w) / w.std()).max()) for n, w in want.items())
assert far < 1e-3 and np.load(O / "w1.npz")["p8"].shape == (2, 12, 8192) and len(want) == 18, far
print(f"PASS: 18 networks, box averages equal a direct sum over voxels ({far:.0e}), saved codes and starts come back")


def broken(name, f, change, words):
    keep = f.read_bytes()
    (O / f"{name}.npz").unlink()
    change()
    code, said = go()
    f.write_bytes(keep)
    assert code != 0 and words in said and not (O / f"{name}.npz").exists(), said[-500:]
    go()
    print("PASS: stops:", next(x for x in said.splitlines()[::-1] if "FAILS" in x)[:150])


f = A / "stage344/exports" / f"{E.RUNS['q'][0].format(1)}_step00020.npz"
broken("q1", f, lambda: np.savez(f, **{k: (v[::-1] if k.startswith("code") else v) for k, v in dict(np.load(f)).items()}), "saved code only within")
f2 = A / "runs" / E.RUNS["s"][0].format(2) / "report.json"
broken("u2", f2, lambda: f2.write_text(json.dumps({"history": [{"step": 0, "heldout": {"cross_view_code_r": .1}}]})), "rebuilt start")
f3 = A / "runs" / E.RUNS["w"][0].format(42) / "model_00020.pt"
broken("w42", f3, lambda: shutil.copy(f3.with_name("model_00010.pt"), f3), "checkpoint of step")
print("ALL TESTS PASS")
