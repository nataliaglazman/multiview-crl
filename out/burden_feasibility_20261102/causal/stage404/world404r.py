"""Stage 404's rehearsal of the reading job on made-up people, in a copy of stage 384's rehearsal folder (world384r.py's people). The made-up codes of T hold signals that S's lack; the autoencoder's hold
less than S's. So the right word is known: 1 TUNING HELPS; and T - AE must come out larger than S - AE.
   python world404r.py make ADNI                 runs in that checkout, with the job's PYTHONPATH
   python world404r.py driver SCRIPT ARGS        SCRIPT with the made-up table"""
import json
import runpy
import sys
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni):
    import read404 as R
    import score305 as S

    adni, r = Path(adni), np.random.default_rng(404)
    mix = lambda s: np.stack([s @ r.standard_normal((s.shape[1], 512)) / s.shape[1] ** 0.5 + 1.5 * r.standard_normal((Z.N, 512)) for _ in range(2)])
    for k, path in R.Q.CODES.items():
        if k == "Rc0":
            continue
        path = adni / path
        path.parent.mkdir(parents=True, exist_ok=True)
        x = mix(np.hstack([Z.Z, Z.E]) if k[0] == "T" else Z.Z[:, :20] if k[0] == "A" else Z.Z)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"step": 20000 if k[0] == "T" else 40000 if k[0] == "A" else 20000, "made": "up"})
    o = adni / "stage404"
    (o / "curves").mkdir(parents=True, exist_ok=True)
    (o / "CHOICE").write_text("B\n")
    for s in R.SEEDS:
        (o / f"curves/final_s{s}.json").write_text(json.dumps({"arm": "B", "seed": s, "round": "final", "start": {"made": "up"}, "training": {"made": "up"}, "curve": [{"step": k} for k in range(0, 20001, 2000)]}))
        (o / f"DONE_final_s{s}").write_text("made up\n")
    (o / "choice.json").write_text(json.dumps({"people": [710, 180], "scans": {"made": "up"}, "score": {"made": "up"}, "choice": "B", "each": "left out"}))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
