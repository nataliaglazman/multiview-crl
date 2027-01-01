"""Stage 403's rehearsal of the reading job on made-up people, in a copy of stage 384's rehearsal folder (world384r.py's people). The made-up 64-number contrastive code holds signals that the 32-number
one lacks; the made-up 64-number autoencoder code is the 32-number one beside a rotated copy of itself. So the right words are known: 1 yes, 2 yes, 3 not yes.
   python world403r.py make ADNI                 runs in that checkout, with the job's PYTHONPATH
   python world403r.py driver SCRIPT ARGS        SCRIPT with the made-up table"""
import json
import runpy
import sys
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni):
    import read403 as R
    import score305 as S

    o, r = Path(adni) / "stage403", np.random.default_rng(403)
    (o / "joined").mkdir(parents=True, exist_ok=True)
    mix = lambda s: np.stack([s @ r.standard_normal((s.shape[1], 1024)) / s.shape[1] ** 0.5 + 1.5 * r.standard_normal((Z.N, 1024)) for _ in range(2)])
    x = mix(np.hstack([Z.Z, Z.E]))
    S.save(o / "joined", "C64_s42", {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"made": "up"})
    narrow, ids, _ = S.export_of(Path(adni) / R.Q.CODES["Ra"])  # the wide autoencoder code: the narrow one and a rotated copy of it, so nothing new
    turn = np.linalg.qr(r.standard_normal((narrow["train"].shape[2],) * 2))[0]
    assert set(narrow) == set(Z.SPLIT)
    S.save(o / "joined", "A64_s42", {a: np.concatenate([v, v @ turn], axis=2) for a, v in narrow.items()}, ids, {"made": "up"})
    (o / "join.json").write_text(json.dumps({"made": "up"}))
    for g in R.Q.REGIONS:
        for k in ("C64", "A64"):
            (o / f"DONE_{k}_{g}_s42").write_text("made up\n")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
