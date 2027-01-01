"""Stage 405's rehearsal of the reading job on made-up people, in a copy of stage 384's rehearsal folder (world384r.py's people). The made-up code of F holds signals that R1's lacks, at both steps; G's
holds what P1's holds. So the right words are known: 1 yes, 2 yes, 3 not yes.
   python world405r.py make ADNI                 runs in that checkout, with the job's PYTHONPATH
   python world405r.py driver SCRIPT ARGS        SCRIPT with the made-up table"""
import json
import runpy
import sys
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni):
    import read405 as R
    import score305 as S

    adni, r = Path(adni), np.random.default_rng(405)
    mix = lambda s: np.stack([s @ r.standard_normal((s.shape[1], 512)) / s.shape[1] ** 0.5 + 1.5 * r.standard_normal((Z.N, 512)) for _ in range(2)])
    for k, path in R.Q.CODES.items():
        if k == "Rc0":
            continue
        path = adni / path
        path.parent.mkdir(parents=True, exist_ok=True)
        x = mix(np.hstack([Z.Z, Z.E]) if k[0] == "F" else Z.Z[:, :20] if k[0] in "GP" else Z.Z)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"made": "up"})
    o = adni / "stage405"
    (o / "join.json").write_text(json.dumps({"made": "up"}))
    for k in "FG":
        (o / f"DONE_{k}").write_text("made up\n")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
