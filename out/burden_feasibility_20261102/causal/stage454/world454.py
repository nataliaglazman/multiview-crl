"""Stage 454's rehearsal on made-up people (stage 384's world384r.py). No real data.   python world454.py make ADNI WORLD | driver SCRIPT ARGS
apart:  parcels, S and W hold different signals. Right words: LEAVES LESS, STILL ADDS, PARCELS ADD.
same:   all hold the same few signals. Right words: NO GAIN, and neither STILL ADDS nor PARCELS ADD."""
import json
import runpy
import sys
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni, world):
    import read384 as Q
    import read453 as P  # imported first, whole
    import read454 as R
    import all371 as M
    import score305 as S

    adni, signal = Path(adni), np.hstack([Z.Z, Z.E])

    def put(k, x):
        path = adni / P.WHERE[k][0]
        path.parent.mkdir(parents=True, exist_ok=True)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"made": "up"})

    held = {"S": slice(10, 20), "n": slice(20, 30)} if world == "apart" else {}
    for i, k in enumerate(P.WHERE):
        r, seen, width = np.random.default_rng([454, i]), signal[:, held.get(k[0], slice(0, 10))], P.WHERE[k][1]
        put(k, (np.stack([seen @ r.standard_normal((10, width)) / 10**.5] * 2) + (.6 if k[0] == "g" else 1.) * r.standard_normal((2, Z.N, width))).astype(np.float32))
    o = adni / "reference"
    for d in (o / "local", o / "parts", o / "bias", adni / "stage453/parts", adni / "stage421/bias_run/bias"):
        d.mkdir(parents=True, exist_ok=True)
    (o / "local/people.npz").write_bytes((adni / "stage384/local/people.npz").read_bytes())
    for k in P.WHERE:
        Q.gram(o, adni, k)
    for k in R.SAME:
        for h in Q.HOWS:
            Q.arm_part(o, "all", k, 0, h)
            np.save(Q.file_of(adni / "stage453", "all", k, 0, h), np.load(Q.file_of(o, "all", k, 0, h)))
    from joblib import Parallel, delayed

    old = [f"{x}{s}" for x in "rn" for s in R.SEEDS]
    Parallel(n_jobs=3)(delayed(R.one)(o, k, "side", "bias") for k in old)
    left = {}
    for k in old:
        left[k] = dict(np.load(o / f"bias/{k}_0_side.npz"))
        np.savez(adni / f"stage421/bias_run/bias/{k}_0_side.npz", **left[k])
    on = np.array([n not in R.OUT for n in M.NAMES])
    (adni / "halved.json").write_text(json.dumps({said: int((np.median([left[f"{x}{s}"]["bias"][0] for s in R.SEEDS], 0) <= left["r42"]["price"][0] / 2)[on].sum()) for said, x in (("Rs", "r"), ("W", "n"))}))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:4])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        if sys.argv[1] == "result":  # the made-up codes' own counts in place of 52 and 39
            import read454

            read454.HALVED = json.loads((Path(sys.argv[3]) / "halved.json").read_text())
        runpy.run_path(sys.argv[0], run_name="__main__")
