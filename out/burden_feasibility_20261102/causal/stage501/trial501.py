"""Stage 501: a rehearsal of freeze, run and second program on made-up scans, networks and a made-up formula.   python trial501.py [keep]
Only the list of the public scans (who was scanned where) is real. Everything lies in /dev/shm/stage501_trial and is removed at the end; "keep" leaves the made-up scans for another rehearsal, which then uses them."""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

O, HERE = Path("/dev/shm/stage501_trial"), Path(__file__).resolve().parent
LIST, N, TRAIN, TYPES, EDGE, FIELDS = Path("/data/natalia/stage439/scans.csv"), 982, 710, ("t1", "flair"), 96, 24
PROGRAMS = ("steady501.py", "recount501.py", "test501.py", "trial501.py", "env501.sh", "go501.sh")


def brain():
    where = np.stack(np.meshgrid(*(np.linspace(-1, 1, EDGE) for _ in range(3)), indexing="ij"))
    return ((where / np.array([.7, .85, .7])[:, None, None, None]) ** 2).sum(0) < 1


def fields(which):
    from scipy.ndimage import gaussian_filter

    x = np.stack([gaussian_filter(np.random.default_rng([501, which, k]).normal(size=(EDGE,) * 3), 3 + k % 4).astype(np.float32)[brain()] for k in range(FIELDS)])
    return x / x.std(1, keepdims=True)


def scan(shape, person, extra, noise, seed):
    """Smooth patterns in a person's amounts, something of the scanner or the movement, and fine noise; mean 0 and spread 1 inside the brain, 0 outside."""
    from scipy.ndimage import gaussian_filter

    v = shape[0] * 2 + person @ shape * .4 + extra @ shape * .4
    x = np.zeros((EDGE,) * 3, np.float32)
    x[brain()] = v + .5 * gaussian_filter(np.random.default_rng(seed).normal(size=x.shape), .7)[brain()] * 3 + noise * np.random.default_rng([seed, 1]).normal(size=len(v))
    y = x[brain()]
    x[brain()] = (y - y.mean()) / y.std()
    return x.astype(np.float16)


def some_people(t, rows):
    shape, bank = np.load(O / f"fields_{t}.npy"), np.load(O / f"stage439/local/scan_{TYPES[t]}.npy", mmap_mode="r+")
    for i in rows:
        bank[i] = scan(shape, np.random.default_rng([1, i]).normal(size=FIELDS), np.zeros(FIELDS), .1, 10 * i + t)
    bank.flush()


def some_volunteers(rows):
    shape = [np.load(O / f"fields_{t}.npy") for t in range(2)]
    word = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
    for r in rows:
        t, how = TYPES.index(r["view"]), {"headmotion1": .3, "headmotion2": .8}.get(r["condition"], 0)
        extra = (.3 * np.random.default_rng([2, word(r["condition"])]).normal(size=FIELDS) if r["set"] == "A" else how * np.random.default_rng([3, word(r["subject"])]).normal(size=FIELDS) * .5)
        x = scan(shape[t], np.random.default_rng([4, word(r["subject"])]).normal(size=FIELDS), extra, .1 + how, word("_".join(r.values())))
        np.savez(O / "stage439/prep" / ("_".join((r["set"], r["subject"], r["condition"], r["repeat"], r["view"])) + ".npz"), x=x)


def world(jobs):
    import pairs476
    import torch
    from joblib import Parallel, delayed
    from torch import nn

    import trial501 as me

    for f in ("stage439/local", "stage439/prep", "stage439/nets", "stage486", "stage491", "stage501", "program"):
        (O / f).mkdir(parents=True)
    shutil.copy(LIST, O / "stage439/scans.csv")
    L = O / "stage439/local"
    for t in range(2):
        np.save(O / f"fields_{t}.npy", fields(t))
        np.lib.format.open_memmap(L / f"scan_{TYPES[t]}.npy", "w+", np.float16, (N, *(EDGE,) * 3)).flush()
        np.save(L / f"done_{TYPES[t]}.npy", np.ones(N, bool))
    np.save(L / "scan_rows.npy", np.arange(N)), np.savez(L / "people.npz", rows=np.arange(N), held=np.arange(N) >= TRAIN)
    rows = list(csv.DictReader(open(LIST)))
    Parallel(n_jobs=jobs)([delayed(me.some_people)(t, range(i, min(i + 50, N))) for t in range(2) for i in range(0, N, 50)] + [delayed(me.some_volunteers)(rows[i:i + 50]) for i in range(0, len(rows), 50)])
    sums = {}
    for name, f, seed in (("usual", "stage439/nets/contrastive_42.pt", 0), ("42", "stage486/aligned_42.pt", 42), ("1", "stage491/aligned_1.pt", 1), ("2", "stage491/aligned_2.pt", 2)):
        torch.manual_seed(seed)
        state = {}
        for pre in ("encoder.net.", "encoder_v1.net."):
            net = nn.Sequential(*(m for i, j in ((1, 16), (16, 32), (32, 64), (64, 64)) for m in (nn.Conv3d(i, j, 4, stride=2, padding=1), nn.GELU())), nn.Flatten(), nn.Linear(64 * 6**3, 512))
            state |= {pre + k: v for k, v in net.state_dict().items()}
        layer = nn.Linear(512, 292)
        torch.save({"step": 20000, "model": state, "small": {"say.0.weight": layer.weight.detach(), "say.0.bias": layer.bias.detach()}}, O / f)
        sums[name] = hashlib.sha256((O / f).read_bytes()).hexdigest()
    w = np.random.default_rng(1).normal(size=(12, 3, 3, 3)).astype(np.float32)
    w -= w.mean((1, 2, 3), keepdims=True)
    d, inside, one = {"ids": "made up"}, np.flatnonzero(brain()), np.zeros(1, np.float32)
    for v, t in enumerate(TYPES):
        net = pairs476.Random({"kind": "random", "shape": np.array([EDGE] * 3), "brain": inside, "filters": w, "average": one, "spread": one + 1, "middle": one, "matrix": one[:, None]})
        raw = net.numbers(torch.as_tensor(np.load(L / f"scan_{t}.npy", mmap_mode="r")[:24].astype(np.float32))[:, None]).numpy()
        loud = np.linspace(3, .3, 292, dtype=np.float32) / 300
        d |= {f"kind_{v}": "random", f"shape_{v}": np.array([EDGE] * 3), f"brain_{v}": inside, f"filters_{v}": w, f"average_{v}": raw.mean(0), f"spread_{v}": raw.std(0) + 1e-3, f"middle_{v}": raw.mean(0) * 0,
              f"matrix_{v}": np.random.default_rng(5).normal(size=(raw.shape[1], 292)).astype(np.float32) * loud}
    np.savez(O / "stage501/asked_B.npz", **d)
    sums["formula"] = hashlib.sha256((O / "stage501/asked_B.npz").read_bytes()).hexdigest()
    (O / "sums.json").write_text(json.dumps(sums))


def main(jobs=5):
    begun = time.time()
    P, env, good = O / "program", {**os.environ, "S439": str(O / "stage439"), "S501": str(O)}, []
    try:
        if not (O / "sums.json").exists():
            shutil.rmtree(O, ignore_errors=True)
            world(jobs)
            print(f"made-up world: {time.time() - begun:.0f} s", flush=True)
        shutil.rmtree(P)
        P.mkdir()
        for f in PROGRAMS:
            shutil.copy(HERE / f, P)
        (P / "gates.json").write_text("{}\n")
        go = lambda what: subprocess.run(["bash", "go501.sh", what], cwd=P, env=env, capture_output=True, text=True)
        (P / "RULES.md").write_text("Expected: (blank: to be filled in before freezing)\n")
        early, blank = go("run"), go("freeze")
        good.append(early.returncode != 0 and "REFUSED" in early.stdout and blank.returncode != 0 and "REFUSED" in blank.stdout and not (P / "steady.json").exists())
        print("ok   nothing runs before the freeze, and no freeze without an expectation" if good[-1] else f"WRONG {early.stdout[-500:]} {blank.stdout[-500:]}", flush=True)
        (P / "RULES.md").write_text("Expected: made up\n")
        good.append(go("freeze").returncode == 0)
        begun, r = time.time(), go("run")
        good.append(r.returncode == 0 and "RECOUNT AGREES" in r.stdout)
        print(r.stdout[-9000:], r.stderr[-1500:] if not good[-1] else "", f"\n{'ok   ' if good[-1] else 'WRONG '}run and second program: {time.time() - begun:.0f} s", flush=True)
    finally:
        if "keep" not in sys.argv:
            shutil.rmtree(O, ignore_errors=True)
    print("REHEARSAL PASSES" if len(good) == 3 and all(good) else "REHEARSAL FAILS")
    return 0 if len(good) == 3 and all(good) else 1


if __name__ == "__main__":
    import trial501 as me

    sys.exit(me.main())
