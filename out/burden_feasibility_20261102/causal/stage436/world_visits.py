"""Made-up numbers for the rehearsal; no real scan, person or measure.   python world_visits.py score O lead|none      python world_visits.py scans ROOT

score: features of 982 + 157 x 2 made-up people as export_visits.py writes them. 'lead': the contrastive networks see change .2 better in noise terms; 'none': both alike.
scans: a small checkout-like adni/ folder with made-up scans, networks with random weights and their saved codes, tables with the real files' columns."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

r = np.random.default_rng(7)


def score(o, world):
    n, new, m = 982, 157, 30
    (o / "local").mkdir(parents=True, exist_ok=True), (o / "feat").mkdir(exist_ok=True)
    mix = np.eye(m) + .15 * r.standard_normal((m, m))
    z, z1 = r.standard_normal((n, m)), r.standard_normal((new, m))
    gap = r.uniform(1, 5, new) * r.choice([-1, 1], new, p=[.35, .65])
    z2 = z1 + .12 * gap[:, None] * (.6 + r.standard_normal((new, m)))
    noise = lambda k: .12 * r.standard_normal((k, m))
    y, y1, y2 = z @ mix + noise(n), z1 @ mix + noise(new), z2 @ mix + noise(new)
    y1[r.random(y1.shape) < .03] = np.nan
    fit = np.zeros(n, bool)
    fit[r.permutation(n)[:710]] = True
    np.savez(o / "local/people.npz", bank=np.arange(n), fit=fit, y_bank=y, y1=y1, y2=y2, names=np.array(["brain", "ventricle", "hippocampus", "wmh"] + [f"x{i}" for i in range(m - 4)]), families=np.array(["main"] * 4 + ["SV", "CV", "SA", "TA"] * 5 + ["SV"] * 2 + ["adjusted"] * 4),
             where=np.array(["far"] * new), row=np.arange(new), gap=gap, scanner_known=np.ones(new, bool), same=r.random(new) < .8, split=r.choice(["val", "test", "outside"], new), twin=np.zeros(new))
    wide = {"code": 512, "p8": 8192}
    for k in "stqumb":
        for s in (42, 1, 2):
            got = {}
            for layer, w in wide.items():
                a = r.standard_normal((2, m, w)) / m**.5
                e = {"lead": {"s": .7, "m": .7}, "none": {}}[world].get(k, 1.3) * (1 if layer == "code" else 4)
                see = lambda q: np.stack([np.tanh((q + .25 * r.standard_normal(q.shape)) @ a[v]) + e * r.standard_normal((len(q), w)) for v in range(2)]).astype(np.float32)
                got |= {f"{layer}_bank": see(z), f"{layer}_1": see(z1), f"{layer}_2": see(z2)}
                for x in got.values():
                    x[:, :, 5] = 0 if layer == "p8" and x.shape[2] == 8192 else x[:, :, 5]
            np.savez(o / f"feat/{k}{s}.npz", **got)


def scans(root):
    import export_visits as V
    import torch
    import warm

    A, sizes, edge = root / "adni", {"train": 712, "val": 180, "test": 100}, 96
    base = r.random((6, 12, 12, 12))
    scan = lambda k: np.kron(np.tensordot(r.random((k, 6)), base, 1), np.ones((1, 8, 8, 8))).astype(np.float16)
    for d in ("bank_n4_96", "stage384/local", "stage105", "stage138", "stage212", "stage319/visits", "stage327/near", "runs"):
        (A / d).mkdir(parents=True, exist_ok=True)
    who = [f"made{i:04d}" for i in range(sum(sizes.values()) + 20)]
    at, ids = 0, []
    for s, k in sizes.items():
        ids.append(np.array(who[at : at + k]))
        np.save(A / f"bank_n4_96/{s}_ids.npy", ids[-1])
        for v in V.VIEWS:
            np.save(A / f"bank_n4_96/{s}_{v}.npy", scan(k))
        at += k
    every = np.concatenate(ids)
    np.save(A / "stage384/ids.npy", every)
    np.savez(A / "stage384/local/people.npz", rows=np.r_[np.arange(710), np.arange(712, 984)], held=np.r_[np.zeros(710, bool), np.ones(272, bool)])
    box = np.full((edge,) * 3, -1)
    box[16:80, 16:80, 16:80] = np.arange(256).reshape(8, 8, 4).repeat(8, 0).repeat(8, 1).repeat(16, 2)
    np.savez(A / "stage212/parcels212.npz", GEO256=box)
    columns = open(Path.home() / "projects/siemens/data_adni/freesurfer.csv").readline().strip().replace('"', "").split(",")
    rows, uid = [], 0

    def fs(person):
        nonlocal uid
        uid += 1
        rows.append({c: f"{r.uniform(500, 900):.3f}" if c.startswith("ST") else "" for c in columns} | {"FSVER": "7.1", "IMAGEUID": uid, "RUNDATE": "2020-01-01", "PTID": person, "EXAMDATE": "2020-01-01"})
        return uid

    with open(A / "stage105/anchors.csv", "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["subject", "fs_imageuid"]), c.writerows([p, fs(p)] for p in every)
    pick = {"far": [*who[0:3], *who[715:735], *who[992:998]], "near": [*who[5:8], *who[900:915], *who[1000:1006]]}
    for w, folder in V.VISITS.items():
        with open(A / folder / "people.csv", "w", newline="") as f:
            c = csv.writer(f)
            c.writerow(["subject", "gap_years", "fs_uid1", "fs_uid2", "scanner1", "scanner2"])
            c.writerows([p, f"{r.choice([-3, 1.5, 3])}", fs(p) if i % 7 else "", fs(p), "a", r.choice(["a", "b"])] for i, p in enumerate(pick[w]))
        k = len(pick[w])
        np.save(A / folder / "keep.npy", np.arange(k) != 10)
        for n in (1, 2):
            for v in V.VIEWS:
                np.save(A / folder / f"visit{n}_{v}.npy", scan(k))
    with open(A / "stage138/freesurfer.csv", "w", newline="") as f:
        c = csv.DictWriter(f, columns)
        c.writeheader(), c.writerows(rows)
    if len(sys.argv) > 3:  # tables and scans only
        return
    for i, (kind, (run, step, stage)) in enumerate(V.NETS.items()):
        for s in V.SEEDS if run else ():
            torch.manual_seed(100 * i + s)
            nets = [warm.FlatEncoder(1, edge, 512).net.eval() for _ in V.VIEWS]
            d = A / "runs" / run.format(s)
            d.mkdir(parents=True), (A / stage / "exports").mkdir(parents=True, exist_ok=True)
            torch.save({"step": step, "model": {f"{e}.net.{k}": v for e, n in zip(("encoder", "encoder_v1"), nets) for k, v in n.state_dict().items()}}, d / f"model_{step:05d}.pt")
            with torch.no_grad():
                code = {f"code_{x}": np.stack([np.concatenate([n(torch.from_numpy(np.asarray(b, np.float32))[:, None]).numpy() for b in np.array_split(np.load(A / f"bank_n4_96/{x}_{v}.npy"), 12)]) for n, v in zip(nets, V.VIEWS)]) for x in V.SPLITS}
            np.savez(A / stage / "exports" / f"{run.format(s)}_step{step:05d}.npz", **code, **{f"ids_{x}": y for x, y in zip(V.SPLITS, ids)})
    print("made", json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    score(Path(sys.argv[2]), sys.argv[3]) if sys.argv[1] == "score" else scans(Path(sys.argv[2]))
