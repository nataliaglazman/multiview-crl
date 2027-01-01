"""Stage 326, before any region run: does the spot read the same from two regions side by side as from all 16? Codes that exist, same people:
stage 302's cube codes stand in g09's place, stage 300's codes for the other regions. Two arms of the cube, seeds 6-10: "holds it" (random batches)
and "lost it" (look-alike batches). Each line: the region alone, with g01, with all 15 others; own-part R2 of the spot, lower of T1 and FLAIR.

    python causal/stage326/pair326.py holds|lost >> sizing/pair.txt        (from the repository root)"""

import json
import sys
from pathlib import Path

import numpy as np

import read326 as K

D = Path(__file__).resolve().parents[2]
ARMS = {"holds": "_nb1999", "lost": ""}


def main(arm):
    name = f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_cube{ARMS[arm]}_codebatch_predict0_c8_20k_s"
    for i, seed in enumerate(range(6, 11)):
        with np.load(D / f"causal/stage302/bundles/{name}{seed}.npz", allow_pickle=True) as b:
            names, own = json.loads(str(b["meta"]))["content_factor_names"], b["z_own"].astype(float)
            cube = [b["emb_view1"].astype(float), b["emb_view2"].astype(float)]
        with np.load(D / f"causal/stage300/codes/er_s{166 + i}.npz") as b:
            regional = b["code_test"].astype(float)
        j, row = names.index("spot"), []
        for blocks in ([9], [1, 9], list(range(16))):
            got = []
            for v in (0, 1):
                r = [regional[v][:, 8 * k : 8 * k + 8] for k in range(16)]
                r[9] = cube[v]
                got.append(K.read_gpu(np.hstack([r[k] for k in blocks]), own[:, [j]], [8] * len(blocks))[0])
            row.append(min(got))
        print(f"{arm}, seed {seed}: the region alone {row[0]:.2f}, with one other {row[1]:.2f}, with all 15 others {row[2]:.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
