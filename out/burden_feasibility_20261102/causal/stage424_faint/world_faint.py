"""Rehearsal of the add-on on made-up people (stage 384's world384r.py, 300 of them, 80 new). The faintest third's own part is made of signals E, the other measures' of signals Z. World "differs": T (and T2, more) holds E and S does
not. World "same": T holds what S holds. The reading job's folder is made with stage 384's own programs (products, plain readings, the middle of three), not with faint424.py.   python world_faint.py ADNI SOURCE differs|same"""
import json
import sys
from pathlib import Path

import fair344
import numpy as np
import read384 as Q
import world384r as Z

adni, source, world = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
import all371 as X  # noqa: E402

H = Path(__file__).resolve().parent
o = adni / source
for d in ("local", "parts"):
    (o / d).mkdir(parents=True)
(o / "local/people.npz").write_bytes((adni / "stage384/local/people.npz").read_bytes())
r = np.random.default_rng(424)
faint = np.isin(X.NAMES, json.loads((H / "groups419.json").read_text())["groups"]["faint"])
own = Z.Z @ r.standard_normal((Z.D, 253)) / Z.D**.5
own[:, faint] = Z.E @ r.standard_normal((6, int(faint.sum()))) / 6**.5
own += .5 * r.standard_normal(own.shape)
(adni / "stage418d/local").mkdir(parents=True, exist_ok=True)
np.savez(adni / "stage418d/local/own.npz", own=own[Z.ROWS], size=r.standard_normal((len(Z.ROWS), 10)), structures=np.array([f"s{i}" for i in range(10)]))
some, much = np.hstack([Z.Z, .7 * Z.E]), np.hstack([Z.Z, 1.4 * Z.E])
holds = {"S": Z.Z, "T": some if world == "differs" else Z.Z, "AE": Z.Z[:, :20]} | ({"T2": much, "AE2": Z.Z[:, :20]} if source == "stage424" else {})
Q.CODES, Q.ARMS = {f"{k}{i}": "" for k in holds for i in range(3)}, {k: [[f"{k}{i}"] for i in range(3)] for k in holds}
code = {b: np.stack([holds[b[:-1]] @ r.standard_normal((holds[b[:-1]].shape[1], 512)) / holds[b[:-1]].shape[1]**.5 + 1.5 * r.standard_normal((Z.N, 512)) for _ in range(2)]) for b in Q.CODES}
Q.chunks_of = lambda O, A, b: [code[b]]
main = X.weights(X.COUNTS)
for b in Q.CODES:
    Q.gram(o, adni, b)
for k in Q.ARMS:
    for i in range(3):
        Q.arm_part(o, "all", k, i, "side")
(o / "result.json").write_text(json.dumps({"R2": {f"{k}; {Q.BOTH}": Q.ends(fair344.drawn(Q.reading(o, k, Q.BOTH) @ main), 95.0) for k in Q.ARMS}}))
(adni / "logs").mkdir(exist_ok=True)
(adni / f"logs/{source}_read.log").write_text("made up\nnow JOB DONE reading\n")
print("made", world, source, "plain R2", {k: round(v[0], 3) for k, v in json.loads((o / "result.json").read_text())["R2"].items()})
