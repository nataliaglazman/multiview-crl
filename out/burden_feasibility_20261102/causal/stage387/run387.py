"""Stage 387: check the scenes, train the six settings, read them.

    python run387.py check                 checks 2 and 3 -> out/scenes.json
    python run387.py train                 ALL-11 first; stops if check 1 fails; then FOUR-11 and FOUR-7
    python run387.py train --tiny DIR      1,000 steps, 2 seeds: a rehearsal
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import read332 as Rd
import scenes332 as S
import scenes387 as N
import train332 as T

HERE = Path(__file__).resolve().parent
RUNS = Path("/data/natalia/synthetic_banks/stage387")
READS = (0, 2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000)
SETTINGS = {f"{a}_{f}": (f"{f}05", N.FACTORS if a == "ALL-11" else N.FOUR[f"{f}05"], int(a[-2:].strip("-"))) for a in ("ALL-11", "FOUR-11", "FOUR-7") for f in ("disc", "stripes")}
KEEP, LIMIT = .40, 60 * 60


def auc(score, label):
    from scipy.stats import rankdata
    r, pos = rankdata(score), label == 1
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def straight_line(pictures):
    """AUC of a ridge on the pixels that tells class 1 from class 0. pictures: (class 0, class 1), each scenes x 4,096; the first half fits, the second is scored."""
    half = len(pictures[0]) // 2
    x, y = torch.cat([p[:half] for p in pictures]), torch.cat([torch.full((half,), v, dtype=torch.float64, device=pictures[0].device) for v in (-1., 1.)])
    mean = x.mean(0)
    x = x - mean
    gram = x.T @ x
    w = torch.linalg.solve(gram + 1e-3 * gram.diagonal().mean() * torch.eye(len(gram), dtype=gram.dtype, device=gram.device), x.T @ y)
    t = torch.cat([p[half:] for p in pictures]) - mean
    return auc((t @ w).cpu().numpy(), np.repeat([0, 1], half))


def second(shared, name, seeds, count=2000, strength=None):
    """The second pictures of len(seeds) x count example scenes, as double rows."""
    N.SHARED["now"] = shared
    return torch.cat([N.scenes("example", s, 0, count, strength or S.SETS[name], "cuda")["pictures"][:, 1].flatten(1).double() for s in seeds])


def check():
    out = {}
    for f in ("disc", "stripes"):
        name, four = f"{f}05", N.FOUR[f"{f}05"]
        n = S.numbers(np.random.default_rng([332, S.KINDS["example"], 1000, 0]), 20000)
        a, b = N.redraw(n, "example", 1000, 0, N.FACTORS), N.redraw(n, "example", 1000, 0, four)
        assert np.array_equal(a["seen"], n["seen"]) and np.allclose(a["z2"], n["z"], atol=1e-12) and np.array_equal(b["seen"][:, 0], n["seen"][:, 0])
        kept = [j for j, x in enumerate(N.FACTORS) if x in four]
        assert np.array_equal(b["z2"][:, kept], a["z2"][:, kept]), "a shared factor changed"
        ua, ub = a["seen"][:, 1], b["seen"][:, 1]
        r = [float(np.corrcoef(b["own"][:, j], b["own2"][:, j])[0, 1]) for j in range(8)]
        pics = second(N.FACTORS, name, range(2000, 2010)), second(four, name, range(3000, 3010))
        o = out[f] = dict(
            mean=float(abs(ua.mean(0) - ub.mean(0)).max()), spread=float(abs(ua.std(0) - ub.std(0)).max()), links=float(abs(np.corrcoef(ua.T) - np.corrcoef(ub.T)).max()),
            auc=straight_line(pics),
            auc_control=straight_line((pics[0], second(four, name, range(4000, 4010), strength={f: .1}))),   # the faint factor drawn at x 0.1: the reader must notice
            redrawn=max(abs(v) for j, v in enumerate(r) if j not in kept), shared=min(r[j] for j in kept))
        o["passes"] = o["mean"] < .03 and o["spread"] < .03 and o["links"] < .03 and .47 <= o["auc"] <= .53 and o["redrawn"] < .05 and o["shared"] > .999
        print(f, json.dumps(o))
    ok = all(o["passes"] for o in out.values())
    held = {name: N.held_out(name, N.FACTORS)["sha"] == S.RECORDED[name] for name in N.FOUR}
    out["passes"] = ok and all(held.values())
    print("held-out scenes of ALL are stage 332's:", held, "| CHECKS 2 AND 3", "PASS" if out["passes"] else "FAIL")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/scenes.json").write_text(json.dumps(out, indent=1))


def read(folder, name, shared):
    """R2 (step x run x look x factor), each look against its own drawn own parts; and the matching on the held-out scenes."""
    got, held = np.load(folder / "run.npz"), N.held_out(name, shared)
    own = held["own"], held["own2"]
    r2 = np.array([[[Rd.read(look, own[l], "cuda") for l, look in enumerate(run)] for run in step] for step in got["codes"]])
    rng = np.random.default_rng(387)
    groups = np.concatenate([rng.permutation(S.HELD_OUT)[:992].reshape(31, 32) for _ in range(20)])   # 620 groups of 32
    right, loss = [], []
    for step in got["codes"]:
        c = torch.as_tensor(step, device="cuda")                       # run x look x scene x unit
        r, l = 0, 0
        for g in groups:
            z = T.F.normalize(T.level(c[:, :, g]), dim=-1)
            alike = z[:, 0] @ z[:, 1].transpose(1, 2)
            me = torch.arange(32, device="cuda")
            r = r + ((alike.argmax(1) == me).float().mean(1) + (alike.argmax(2) == me).float().mean(1)) / 2
            l = l + T.match_loss(c[:, :, g])
        right.append((r / len(groups)).cpu().numpy()); loss.append((l / len(groups)).cpu().numpy())
    np.savez(folder / "reads.npz", steps=got["steps"], r2=r2, right=np.array(right), loss=np.array(loss))
    return got["steps"].tolist(), r2


def train(root, steps, seeds, reads):
    assert json.loads((HERE / "out/scenes.json").read_text())["passes"]
    T.S, T.READS, start = N, reads, time.time()
    failed = False
    for key, (name, shared, units) in SETTINGS.items():
        used = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()

        assert set(used) <= {str(os.getpid())}, f"someone else uses the card: {used}"
        if time.time() - start > LIMIT:
            print("STOPPED at 60 minutes", flush=True); return
        if key == "FOUR-11_disc" and failed:
            print("CHECK 1 FAILS: stopped", flush=True); return
        N.SHARED["now"], T.UNITS = shared, units
        if not (root / key / "reads.npz").exists():
            T.train(name, "match", "random", seeds, steps, root / key, device="cuda")
            at, r2 = read(root / key, name, shared)
        else:
            d = np.load(root / key / "reads.npz"); at, r2 = d["steps"].tolist(), d["r2"]
        if key.startswith("ALL") and 20000 in at:
            kept = int((r2[at.index(20000), :, :, N.FACTORS.index(key.split("_")[1])].min(1) >= KEEP).sum())
            print(f"CHECK 1, {key}: {kept} of {len(seeds)} keep it at 20,000 steps", flush=True)
            failed |= kept > 2
        print(f"READ {key} after {time.time() - start:.0f} s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif "--tiny" in sys.argv:
        train(Path(sys.argv[3]), 1000, range(101, 103), (0, 500, 1000))
    else:
        RUNS.mkdir(exist_ok=True)
        train(RUNS, 50000, range(1, 11), READS)
