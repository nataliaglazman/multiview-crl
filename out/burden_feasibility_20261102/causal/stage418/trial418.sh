#!/bin/bash
# Stage 418: attempts A and B on stage 409's made-up world (its folder with 'out' as argument), processor only.   bash trial418.sh WORLD N_TRAIN
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=${1:?} D=out/burden_feasibility_20261102; cd "$W" || exit 1
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH S409_TRAIN=$2 S409_PROCS=4 S418_THREADS=4
mkdir -p "$D/stage418"; cp "$S"/{RULES.md,look418.py,job418.sh} "$D/stage418/"
python - "$D/adni" <<'P'
import sys
from pathlib import Path
import numpy as np
a = Path(sys.argv[1])
for v in ("t1", "flair"):   # "before drawing": other values in two small blocks
    for s in ("train", "val", "test"):
        x = np.load(a / f"stage355/bank_spots32/{s}_{v}.npy")
        for q in (40, 52):
            c = x[:, q:q + 5, q:q + 5, q:q + 5]
            c[c != 0] += .25
        np.save(a / f"bank_n4_96/{s}_{v}.npy", x)
P
sed -i "s/banks.sha256:[0-9a-f]*/banks.sha256:$(sha256sum "$D/stage364/banks.sha256" | cut -c1-12)/" "$D/stage418/job418.sh"
(cd "$D/stage418" && sha256sum RULES.md look418.py job418.sh > frozen.sha256)
bash "$D/stage418/job418.sh"
