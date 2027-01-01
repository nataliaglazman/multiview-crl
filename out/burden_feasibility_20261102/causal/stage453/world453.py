"""Stage 453's rehearsal on made-up people (stage 384's world384r.py). No real data.
   python world453.py make ADNI WORLD       python world453.py driver SCRIPT ARGS
yes:   S and n hold signals that the plain codes lack; each parcel has a part of its own. Right words: WORTH TRAINING, ADDS; the leftover finds its person far above chance.
no:    S is one more plain copy, n is like d, parcels hold only what they share. Right words: not WORTH TRAINING, not ADDS; the others tell more, the leftover is near chance."""
import json
import runpy
import sys
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni, world):
    import read384 as Q
    import read453 as R
    import score305 as S

    adni, yes = Path(adni), world == "yes"
    signal = np.hstack([Z.Z, Z.E])

    def put(k, x):
        path = adni / R.WHERE[k][0]
        path.parent.mkdir(parents=True, exist_ok=True)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"made": "up"})

    def view(seen, width, seed, noise, own=0):
        r = np.random.default_rng([453, seed])
        x = np.stack([seen @ r.standard_normal((seen.shape[1], width)) / seen.shape[1] ** .5] * 2)
        if own:
            x += np.random.default_rng([99, own]).standard_normal((Z.N, 8)) @ r.standard_normal((8, width)) / 8**.5  # a parcel's own part, in both scans
        return (x + noise * r.standard_normal((2, Z.N, width))).astype(np.float32)

    few = signal[:, :10]
    for i, k in enumerate(R.WHERE):
        width = R.WHERE[k][1]
        if k[0] == "g":
            put(k, view(few, width, i, .6, own=1 + int(k[1:3]) if yes else 0))
        else:
            put(k, view(signal if yes and k[0] in "Sn" else few, width, i, 1.))
    (adni / "stage426/parts").mkdir(parents=True, exist_ok=True)
    o = adni / "reference"
    (o / "local").mkdir(parents=True, exist_ok=True)
    (o / "parts").mkdir(exist_ok=True)
    (o / "local/people.npz").write_bytes((adni / "stage384/local/people.npz").read_bytes())
    main = next(iter(Q.groups().values()))
    for k in (*R.OLD, *(f"{x}{s}" for x in "nd" for s in R.SEEDS)):
        Q.gram(o, adni, k)
        for h in Q.HOWS if k in R.OLD else ("side",):
            Q.arm_part(o, "all", k, 0, h)
    for k, was in R.OLD.items():
        for h in Q.HOWS:
            np.save(Q.file_of(adni / "stage426", "all", was, 0, h), np.load(Q.file_of(o, "all", k, 0, h)))
    (adni / "stage421").mkdir(exist_ok=True)
    (adni / "stage421/result.json").write_text(json.dumps({"arms": {f"{was}_side": {"copies": [float((1 - np.load(Q.file_of(o, "all", f"{k}{s}", 0, "side")))[0] @ main) for s in R.SEEDS]} for k, was in (("n", "n"), ("d", "c"))}}))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:4])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
