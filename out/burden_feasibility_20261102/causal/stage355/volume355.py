"""Stage 355, described only (asked for on 27 Dec 2026, after the first pair was read): brain volume read from the same codes, with the same reader and people as pilot355.py's reads.
Tells a badly trained network from one that lost the spots.   python volume355.py OUT.json TAG ... --adni A       Group results only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import pilot355 as P


def main():
    import code_to_code as T
    import core281
    import score260
    import score305
    import score345
    import spot340 as S
    import spots355

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("tags", nargs="+")
    p.add_argument("--adni", type=Path, required=True)
    a = p.parse_args()
    score345.UNITS = P.UNITS
    n, volume, _, _ = spots355.people_of(a.adni)
    ids = {s: np.load(a.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in P.SPLITS}
    predict, folds, m = score305.predict_blocks(P.UNITS), T.fold_list(len(volume)), len(volume) - n
    rows, out = np.vstack([np.arange(m), np.random.default_rng(P.SEED).integers(m, size=(P.DRAWS, m))]), {}
    for tag in a.tags:
        score260.CURRENT["label"], out[tag] = f"volume {tag}", {}
        for step, file in P.files_of(a.adni, tag, 20000, 2000).items():
            both = score345.codes(file, step, ids)
            got = [P.ends(S.r2(volume[n:], core281.cross_predict(both[v], volume[:, None], folds, predict)[1]["kernel"][n:, 0], rows)) for v in range(2)]
            out[tag][step] = dict(zip(P.VIEWS, got))
            print(f"{tag} step {step}: brain volume, T1 {got[0][0]:.3f} [{got[0][1]:.3f}, {got[0][2]:.3f}], FLAIR {got[1][0]:.3f} [{got[1][1]:.3f}, {got[1][2]:.3f}]", flush=True)
    a.out.write_text(json.dumps(out))
    print("VOLUME DONE")


if __name__ == "__main__":
    main()
