"""Stage 418, attempt G1 (rules: RULES_I.md): the changed scans, once for all three networks. Processor only; one row a person, so they stay on the cluster.
  python make418.py "three levels" --adni A --out FOLDER"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import inputs418 as I
import layers409 as L
import look418 as K

KINDS = ("turned up", "equal", "equal turned up", "three levels", "three levels turned up")


def values(kind, at, x, shape):
    """(which voxels, one array of people x voxels a channel)."""
    if kind == "turned up":
        return at, [K.turned_up(x)]
    brain = K.spreads(x)[0]
    if kind.startswith("three levels"):
        p = I.V.levels(at, x, shape)
        return at[brain], np.split(K.turned_up(np.concatenate(p, axis=1)), 3, axis=1) if kind.endswith("turned up") else p
    z = K.equal(x)
    return at[brain], [(K.turned_up(z) if kind.endswith("turned up") else z)[:, brain]]


def main():
    q = argparse.ArgumentParser()
    q.add_argument("kind", choices=KINDS)
    q.add_argument("--adni", type=Path)
    q.add_argument("--out", type=Path)
    a = q.parse_args()
    K.free()
    kind, bank = a.kind, a.adni / "bank_n4_96"
    ids = {s: np.load(bank / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in L.SPLITS}
    n = {s: len(i) for s, i in ids.items()}
    if n["train"] != L.N:
        L.stop("another number of training people")
    K.N_FIT = L.N
    scans = [np.concatenate([np.load(bank / f"{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]) for v in L.VIEWS]
    shape, vox, notes = scans[0].shape[1:], K.flat(scans), {}
    del scans
    for v, (at, x) in zip(L.VIEWS, vox):
        where, parts = values(kind, at, x, shape)
        whole = np.stack(parts, axis=1).astype(np.float16)
        if not np.isfinite(whole).all():
            L.stop("the changed scans are not finite")
        fit, rest = whole[:L.N].astype(np.float32), whole[L.N:].astype(np.float32)
        notes[v] = {"voxels": len(where), "channels": whole.shape[1], "spread of the training people's values": [float(fit[:, c].std()) for c in range(whole.shape[1])], "of the others'": [float(rest[:, c].std()) for c in range(whole.shape[1])],
                    "largest voxel mean over training people": float(np.abs(fit.mean(0, dtype=np.float64)).max()), "largest value": float(np.abs(whole).max())}
        np.save(a.out / f"where_{v}.npy", where)
        i = 0
        for s in L.SPLITS:
            np.save(a.out / f"{s}_{v}.npy", whole[i:i + n[s]])
            i += n[s]
        L.say(v, json.dumps(notes[v]))
    (a.out / "about.json").write_text(json.dumps({"kind": kind, "channels": notes["t1"]["channels"], "edge": shape[0], "notes": notes, "ids": {s: hashlib.sha256("\n".join(i).encode()).hexdigest() for s, i in ids.items()}}, indent=1))
    print("MAKE DONE", flush=True)


if __name__ == "__main__":
    main()
