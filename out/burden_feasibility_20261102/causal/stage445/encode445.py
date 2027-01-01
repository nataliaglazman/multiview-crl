"""Stage 445 (rules: RULES.md, RULES_ADD.md): draws the scans and encodes them. Prints group results only.

  python encode445.py bank OUT_FOLDER --adni A        D's scan folder: the training people's FLAIR with the amounts of other people
  python encode445.py codes OUT_FOLDER --adni A       the study scans' codes of S, D and the autoencoder; nothing is read from them
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import spots355 as P

COUNT, TIMES, NEAR, LIMIT, CLEANERS = 32, 4.0, 1e-3, 0.06, 500
SPLITS, VIEWS, STEP = P.SPLITS, P.VIEWS, int(os.environ.get("S445_STEPS", 20000))  # S445_*: only the rehearsal sets one
KINDS = {"S": "stage364/exports/con_32x4_s{}", "D": "stage445/exports/D_s{}", "AE": "stage364/exports/ae_32x4_s{}"}
RUNS = {"S": "adni_n4_96_spots32x4_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}", "AE": "adni_n4_96_spots32x4_uniform_lr3e4_predict0_c512_20k_j1p5_aerecon_scanonly_s{}",
        "D": "adni_n4_96_spots32x4diff_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}"}


def stop(why):
    raise SystemExit(f"CHECK FAILS: {why}")


def shuffled(amount, n):
    """The training people's amounts in another order: the first seed from 445 on whose amounts correlate by less than LIMIT."""
    for seed in range(445, 545):
        other = amount[:n][np.random.default_rng(seed).permutation(n)]
        r = float(np.corrcoef(amount[:n], other)[0, 1])
        if abs(r) < LIMIT:
            return other, seed, r
    stop("no shuffle")


def study_amounts(n):
    """For all people: the study's amount; another one for FLAIR (the check without labels). And CLEANERS training people (row numbers below n_train come later) with two more."""
    return np.random.default_rng([445, 1]).random(n), np.random.default_rng([445, 3]).random(n)


def cleaners(n_train):
    r = np.random.default_rng([445, 2])
    rows = np.sort(r.choice(n_train, min(CLEANERS, n_train), replace=False))
    return rows, r.random((2, len(rows)))


class Drawer:
    """spots355.Scans.planted for some people and any amounts, a few people at a time."""

    def __init__(self, adni, view):
        spot = json.loads((adni / "stage355/place.json").read_text())
        with np.load(adni / f"stage355/draw/draw_{view}.npz") as d:
            if d["voxels"].tolist() != spot["voxels"]:
                stop("the balls' shares are of other places")
            self.a, self.share = d["a"], d["share"]
        self.clean = np.concatenate([np.load(adni / f"bank_n4_96/{s}_{view}.npy") for s in SPLITS])
        if len(self.a) != len(self.clean):
            stop("the balls' shares are of other people")
        self.full, self.cubes = P.full_amount(spot, view), [tuple(slice(i, i + P.SIDE) for i in c) for c in P.corners(spot["voxels"])]

    def draw(self, rows, amount):
        out = np.empty((len(rows), *self.clean.shape[1:]), self.clean.dtype)
        for at in np.array_split(np.arange(len(rows)), max(1, len(rows) // 64)):
            r = rows[at]
            size, change = (self.full * amount[at] * self.a[r])[:, None, None, None], np.zeros((len(r), *self.clean.shape[1:]), np.float32)
            for k, c in enumerate(self.cubes[:COUNT]):
                change[(slice(None), *c)] += TIMES * size * self.share[r, k]
            out[at] = (self.clean[r] + change).astype(self.clean.dtype)
        return out

    def spots(self, rows):
        """Which voxels may change, for each person."""
        some = np.zeros((len(rows), *self.clean.shape[1:]), bool)
        for k, c in enumerate(self.cubes[:COUNT]):
            some[(slice(None), *c)] |= self.share[rows, k] > 0
        return some


def outside(drawer, rows, x, y):
    """Voxels outside the spots that differ, and voxels inside that differ."""
    out = inside = 0
    for at in np.array_split(np.arange(len(rows)), max(1, len(rows) // 64)):
        some, other = drawer.spots(rows[at]), x[at] != y[at]
        out, inside = out + int((other & ~some).sum()), inside + int((other & some).sum())
    return out, inside


def sizes(adni):
    return [len(np.load(adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True)) for s in SPLITS]


def bank(out, adni):
    n, _, _, amount = P.people_of(adni)
    old = adni / "stage355/bank_spots32x4"
    other, seed, r = shuffled(amount, n)
    print(f"SHUFFLE seed {seed}: the training people's T1 and FLAIR amounts correlate {r:+.4f} (limit {LIMIT}); {int((other == amount[:n]).sum())} people keep their amount", flush=True)
    d, rows = Drawer(adni, "flair"), np.arange(n)
    was = np.load(old / "train_flair.npy", mmap_mode="r")
    if not np.array_equal(d.draw(rows, amount[:n]), was):
        stop("the drawing does not give stage 364's scans")
    x = d.draw(rows, other)
    out_, in_ = outside(d, rows, x, was)
    print(f"DRAWN {n} FLAIR scans; stage 364's come out byte for byte with its amounts; voxels outside the spots that differ from stage 364's: {out_}, inside: {in_}", flush=True)
    if out_ or not in_:
        stop("something else than the spots changed")
    part = Path(f"{out}.part_{os.uname().nodename}_{os.getpid()}")
    part.mkdir(parents=True)
    np.save(part / "train_flair.npy", x)
    if not np.array_equal(np.load(part / "train_flair.npy", mmap_mode="r"), x):
        stop("the file is not the scans")
    for f in ["train_t1.npy", "train_ids.npy"] + [f"{s}_{k}.npy" for s in ("val", "test") for k in ("t1", "flair", "ids")]:
        os.symlink((old / f).resolve(), part / f)
    (part / "bank_meta.json").write_text(json.dumps({"made by": "stage 445", "from": "stage355/bank_spots32x4", "training FLAIR": "another person's amount", "shuffle seed": seed}))
    try:
        os.rename(part, out)
        print("BANK DONE", flush=True)
    except OSError:  # another job was first; its folder is whole, because it got its name last
        if not np.array_equal(np.load(Path(out) / "train_flair.npy", mmap_mode="r"), x):
            stop("another job's scans are not these")
        (part / "train_flair.npy").unlink()
        print("BANK DONE (another job was first, with the same scans)", flush=True)


# --- the codes -------------------------------------------------------------------------------------------------------------


class Held:
    """What warm.features needs of a bank: scans in memory."""

    def __init__(self, t1, flair):
        self.t1, self.flair = t1, flair

    def __len__(self):
        return len(self.t1)

    def images(self, i, device):
        import torch

        x = torch.cat([torch.from_numpy(np.asarray(v[i[0] : i[-1] + 1])).to(device).float() for v in (self.t1, self.flair)])
        return x[:, None]


def network(adni, kind, seed, device):
    """The network with the statistics of its saved export."""
    import torch
    import warm
    from torch import nn

    report, model, pool, residual, step = warm.load_ae_run(adni / ("stage445/runs" if kind == "D" else "runs") / RUNS[kind].format(seed), device, True)
    if residual or step != STEP or int(report["args"]["seed"]) != seed:
        stop(f"{kind} {seed} is another run")
    saved = np.load(adni / f"{KINDS[kind].format(seed)}_step{STEP:05d}.npz")
    for v, g in enumerate(pool.gauges):
        for kept, now in zip((g.running_mean, g.running_var) if isinstance(g, nn.BatchNorm1d) else (g.mean, g.var), ("mean", "var")):
            kept.copy_(torch.from_numpy(saved[f"gauge_recomputed_{now}"][v]).to(kept.dtype).to(device))
    return model, pool, saved


def codes(out, adni):
    import warm

    def note(line):  # the checks that passed, kept for the table, also if a later network stops the job
        print(line, flush=True)
        with open(out / "checks.txt", "a") as f:
            f.write(line + "\n")

    t0, device = time.time(), warm.pick_device()
    out.mkdir(parents=True, exist_ok=True)
    todo = [(k, s) for k in ("S", "D", "AE") for s in (1, 2, 3) if not (out / f"{k}_s{s}.npz").exists()]
    if not todo:
        return print("CODES DONE (before this start)")
    n_train, _, _, amount = P.people_of(adni)
    n, everyone = len(amount), np.arange(len(amount))
    (u, v), (who, two), new = study_amounts(n), cleaners(n_train), np.arange(n_train, n)
    scans, same, moved = {}, True, [0, 0]
    for view in VIEWS:
        d = Drawer(adni, view)
        old = np.concatenate([np.load(adni / f"stage355/bank_spots32x4/{s}_{view}.npy") for s in SPLITS[1:]])
        same &= np.array_equal(d.draw(new, amount[new]), old)
        scans[view] = {"study": d.draw(everyone, u), "one": d.draw(who, two[0]), "two": d.draw(who, two[1]), "old": old}
        if view == "flair":
            scans[view]["other"] = d.draw(everyone, v)
            a, b = outside(d, everyone, scans[view]["study"], scans[view]["other"])
            moved = [moved[0] + a, moved[1] + b]
        a, b = outside(d, who, scans[view]["one"], scans[view]["two"])
        moved = [moved[0] + a, moved[1] + b]
        del d
    said = f"stage 364's scans come out byte for byte: {same}; between two amounts, voxels outside the spots that change: {moved[0]}, inside: {moved[1]}"
    if not same or moved[0] or not moved[1]:
        stop("the drawing: " + said)
    note(f"CHECK {said}")
    print(f"drawn after {time.time() - t0:.0f} s", flush=True)
    encode = lambda net, t1, flair: np.stack(warm.features(net[0], Held(t1, flair), device, batch=32, pool=net[1])["code"]).astype(np.float32)
    for kind, s in todo:
        net = network(adni, kind, s, device)
        a, b = scans["t1"], scans["flair"]
        again, saved = encode(net, a["old"], b["old"]), np.concatenate([net[2]["code_val"], net[2]["code_test"]], 1)
        far = float(np.abs(again - saved).max())
        said = f"{kind} seed {s} gives its saved codes again within {far:.1e} (limit {NEAR}); the codes' spread {saved.std():.2f}"
        if not far < NEAR:
            stop(f"a network does not give its saved codes: {said}")
        got = {"study": encode(net, a["study"], b["study"])}
        got["other"] = encode(net, a["study"], b["other"])[1]
        got["one"], got["two"] = encode(net, a["one"], b["one"]), encode(net, a["two"], b["two"])
        if not all(np.isfinite(x).all() for x in got.values()):
            stop("a code is not finite")
        tmp = out / f".{kind}_s{s}.{os.getpid()}.npz"
        np.savez(tmp, far=far, **got)
        os.replace(tmp, out / f"{kind}_s{s}.npz")
        note(f"CHECK {said}")
    print(f"CODES DONE; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("bank", "codes"))
    p.add_argument("out", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    a = p.parse_args()
    {"bank": bank, "codes": codes}[a.what](a.out, a.adni)
