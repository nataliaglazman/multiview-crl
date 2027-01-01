"""Stage 326's reader on codes whose answer is known: stage 302's four arms (40 codes). How many hold the spot's own part (R2 at
least .40 in both views)? Stage 302 counted 0, 0, 0 and 7 of 10 with stage 286's reader. No training; GPU.
From the repository root: python known326.py ARM ...     ARM: w, wr, rn, rr"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import causal_bundle  # noqa: E402
import read326 as R  # noqa: E402

B = HERE.parent / "stage302" / "bundles"
NAMES = {"w": "s302a_codebatch_predict0_c11", "wr": "s302a_nb1999_codebatch_predict0_c11", "rn": "s302a_cube_codebatch_predict0_c8",
         "rr": "s302a_cube_nb1999_codebatch_predict0_c8"}
for arm in sys.argv[1:]:
    low = []
    for seed in range(6, 16):
        with np.load(B / f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_{NAMES[arm]}_20k_s{seed}.npz", allow_pickle=True) as b:
            names, own = json.loads(str(b["meta"]))["content_factor_names"], b["z_own"].astype(np.float64)
            both = [R.read_gpu(b[f"emb_view{v}"].astype(np.float64), own, [b[f"emb_view{v}"].shape[1]]) for v in (1, 2)]
        low.append(np.min(both, axis=0)[names.index("spot")])
    print(f"{arm}: the spot held in {sum(x >= 0.4 for x in low)} of 10 ({' '.join(f'{x:.2f}' for x in low)})", flush=True)
