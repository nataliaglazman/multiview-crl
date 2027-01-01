"""Stage 326's reader on stage 295's ten 10-unit codes of the paper's older network, sulcal width at 40%: is sulcal width's own part
still missed (stage 295 counted 0 of 10 with stage 286's reader)? No training; GPU. From the repository root."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import causal_bundle  # noqa: E402,F401
import read326 as R  # noqa: E402

rows = json.loads((HERE.parent / "stage295/run/scores.json").read_text())["rows"]
low = []
for seed in range(6, 16):
    with np.load(rows[f"a40_c10_s{seed}"]["path"], allow_pickle=True) as b:
        names, own = json.loads(str(b["meta"]))["content_factor_names"], b["z_own"].astype(np.float64)
        low.append(np.min([R.read_gpu(b[f"emb_view{v}"].astype(np.float64), own, [b[f"emb_view{v}"].shape[1]]) for v in (1, 2)], axis=0)[names.index("sulcal")])
print(f"stage 295, 10 units, sulcal width at 40%: held in {sum(x >= 0.4 for x in low)} of 10 ({' '.join(f'{x:.2f}' for x in low)})")
