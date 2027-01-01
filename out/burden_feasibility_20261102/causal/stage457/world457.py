"""Stage 457's rehearsal on made-up people (stage 384's world384r.py). No real data.   python world457.py make ADNI WORLD | driver SCRIPT ARGS
ours, auto:  that side's codes hold more signals. Right words: OURS LEADS / OURS LEAVES LESS, and the reverse.
same:        both hold the same few. Right words: no lead and no less bias on either side."""
import json
import runpy
import sys
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni, world):
    import read384 as Q
    import read453 as P
    import read457 as R
    import score305 as S
    from joblib import Parallel, delayed

    adni, signal = Path(adni), np.hstack([Z.Z, Z.E])
    for i, (k, (f, width)) in enumerate(P.WHERE.items()):
        auto = k in R.EACH or k in R.AUTO or k == "Ap"
        wide = 20 if world == ("auto" if auto else "ours") else 10
        r, path = np.random.default_rng([457, i]), adni / f
        path.parent.mkdir(parents=True, exist_ok=True)
        x = (np.stack([signal[:, :wide] @ r.standard_normal((wide, width)) / wide**.5] * 2) + (.6 if width == 32 else 1.) * r.standard_normal((2, Z.N, width))).astype(np.float32)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"made": "up", "step": 20000})
    o = adni / "reference"
    for d in (o / "local", o / "parts", o / "bias", adni / "stage454/parts", adni / "stage454/bias", adni / "stage384/parts", adni / "stage427/parts", adni / "stage427/bias_run/bias"):
        d.mkdir(parents=True, exist_ok=True)
    (o / "local/people.npz").write_bytes((adni / "stage384/local/people.npz").read_bytes())
    for k in P.WHERE:
        Q.gram(o, adni, k)
    Parallel(n_jobs=3)(delayed(R.one)(o, k, h, "arms") for k in (*R.FROM454, "Ap", *R.AUTO) for h in Q.HOWS)
    Parallel(n_jobs=3)(delayed(R.one)(o, k, "side", "bias") for k in (*R.KINDS["OURS"], *R.AUTO))
    for h in Q.HOWS:
        for k in R.FROM454:
            np.save(Q.file_of(adni / "stage454", "all", k, 0, h), np.load(Q.file_of(o, "all", k, 0, h)))
        np.save(Q.file_of(adni / "stage384", "all", "Ra", 0, h), np.load(Q.file_of(o, "all", "Ap", 0, h)))
    for k in R.KINDS["OURS"]:
        (adni / f"stage454/bias/{k}_0_side.npz").write_bytes((o / f"bias/{k}_0_side.npz").read_bytes())
    if world != "same":  # in world "same" stage 427 has not been read yet
        for k in R.AUTO:
            np.savez(adni / f"stage427/parts/{k}.npz", **{h: np.pad(np.load(Q.file_of(o, "all", k, 0, h)), ((0, 0), (0, 12))) for h in Q.HOWS})
            (adni / f"stage427/bias_run/bias/{k}_0_side.npz").write_bytes((o / f"bias/{k}_0_side.npz").read_bytes())


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:4])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
