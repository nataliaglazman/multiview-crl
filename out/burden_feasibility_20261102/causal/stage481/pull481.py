"""Stage 481 (RULES.md), no training and no label: how far down the weakly shared patterns go (t trips), and the numbers that the new network must say.
  python pull481.py O --adni A      asked_B.npz (for the card, no person's values), pull.txt (its first line: TRAIN at t = ..., or STOP), pull.json"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import align474 as M
import check476 as W
import layers409 as L
import pairs476 as P

GRID, FOLDS = np.arange(0, 4.01, .25), 5
USUAL = "plain"


def unturned(both):
    """Takes back layers409.turned: the numbers in the order in which the pairs were chosen."""
    k = both[0].shape[1]
    q = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
    return [np.asarray(x, np.float64) @ q.T for x in both]


def strengths(both, n):
    """Spread of each number over the training people = its strength r_j, up to one factor. Refuses numbers that are not stage 476's."""
    s = [x[:n].std(0) for x in both]
    gap = float(np.abs(s[0] - s[1]).max())
    rise = float(max(0, np.diff(s[0]).max()))
    size = float((s[0] ** 2).mean())
    if not (gap <= 1e-6 and rise <= 1e-6 and abs(size - 1) <= 1e-6 and s[0].min() > 0):
        W.stop(f"the numbers of stage 476 come out differently: scans {gap:.1e} apart, a rise of {rise:.1e}, mean square {size:.6f}")
    return s[0], {"scans apart": gap, "largest rise": rise, "mean square": size}


def factors(s, t):
    """What each kept number is multiplied by, so that its strength is r^(1 + 2t): those with 99% of the strength, mean square 1."""
    new = (s / s[0]) ** (1 + 2 * t)
    share = np.cumsum(new**2) / (new**2).sum()
    k = min(int(np.searchsorted(share, P.KEEP) + 1), len(s))
    return new[:k] / np.sqrt((new[:k] ** 2).mean()) / s[:k]


def at(both, s, t):
    f = factors(s, t)
    return [x[:, :len(f)] * f for x in both]


def agree(both, people):
    """Stage 474's agreement (all numbers; the 64 strongest directions) inside these people: line on four fifths, scored on the rest."""
    parts, total = np.array_split(np.random.default_rng(481).permutation(people), FOLDS), 0
    for o in parts:
        total = total + M.agreement(both, np.setdiff1d(people, o), o).sum(3)
    return (1 - total[:, :, 0] / total[:, :, 1]).mean(1)


def choose(both, s, others, wanted):
    """Agreement of the numbers asked for at every t, and the smallest t above 0 at which they agree at least as well as `wanted`."""
    rows = {float(t): agree(L.turned(at(both, s, t)), others) for t in GRID}
    good = [t for t, a in rows.items() if t > 0 and a[0] >= wanted]
    return (min(good) if good else None), rows


def main(a):
    O, A = a.o, a.adni
    for folder in ("local", "reads", "bias", "logs"):
        (O / folder).mkdir(parents=True, exist_ok=True)
    _, ids, others = W.start(O, A)
    n = W.N
    turned = W.numbers(A / "stage476", "F")
    both = unturned(turned)
    if max(np.abs(x - y).max() for x, y in zip(L.turned(both), turned)) > 1e-9:
        W.stop("the turn of stage 476's numbers can't be taken back")
    s, gate = strengths(both, n)
    usual = agree(W.numbers(A / "stage476", USUAL), others)
    t, rows = choose(both, s, others, float(os.environ.get("S481_WANTED", usual[0])))   # S481_WANTED: a rehearsal on made-up scans only; no job sets it
    table = [f"t {q:4.2f}: agreement {v[0]:.3f}, 64 directions {v[1]:.3f}, {len(factors(s, q)):3d} numbers kept" for q, v in rows.items()]
    said = [f"TRAIN at t = {t:.2f}" if t else "STOP: four trips are not enough", f"usual network, {len(others)} people neither trained nor scored: agreement {usual[0]:.3f}, 64 directions {usual[1]:.3f}", *table]
    note = {"t": t, "usual": usual.tolist(), "people": len(others), "grid": {str(q): [*v.tolist(), len(factors(s, q))] for q, v in rows.items()}, "gate 1": gate}
    if t:
        f = factors(s, t)
        now = at(both, s, t)
        with np.load(A / "stage476/asked_F.npz") as d:
            if str(d["ids"]) != hashlib.sha256("\n".join(ids[:n]).encode()).hexdigest():
                W.stop("stage 476's numbers are of other people")
            new = {k: d[k][:, :len(f)] * f.astype(np.float32) if k.startswith("matrix_") else d[k] for k in d.files}
        path = O / "asked_B.npz"
        np.savez(path.with_name(".asked_B.npz"), **new)
        os.replace(path.with_name(".asked_B.npz"), path)
        import torch

        few = np.linspace(0, n - 1, 20).astype(int)
        for v, card in enumerate(P.load(path)[0]):
            scans = np.load(A / f"bank_n4_96/train_{L.VIEWS[v]}.npy", mmap_mode="r")[few]
            mine, want = card(torch.from_numpy(np.asarray(scans, np.float32))[:, None]).numpy(), now[v][few]
            r = min(float(np.corrcoef(x, y)[0, 1]) for x, y in zip(mine.T, want.T))
            note["gate 1"][f"the card's version, {L.VIEWS[v]}"] = {"lowest r": r, "largest gap": float(np.abs(mine - want).max())}
            if not r >= .99:
                W.stop(f"the version for the card gives other numbers: r {r:.3f}")
        W.keep(O, "asked", now, W.Q.people_of(O, "all"))   # described: the numbers asked for, without a network
        said.insert(1, f"{len(f)} numbers a scan type; strengths of the 1st, 50th, 100th, 200th: " + ", ".join(f"{(f * s[:len(f)])[i]:.2f}" for i in (0, 49, 99, 199) if i < len(f)))
    (O / "pull.json").write_text(json.dumps(note, indent=1))
    (O / ".pull.txt").write_text("\n".join(said) + "\n")
    os.replace(O / ".pull.txt", O / "pull.txt")   # last: the training waits for it
    print("\n".join(said), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    W.K.free()
    main(q.parse_args())
