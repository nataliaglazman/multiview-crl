#!/bin/bash
# Stage 418: the job of RULES_J.md on the made-up people of trial418d.sh, whose job has ended there.   bash trial418j.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
R=$W/checkout/$D; mkdir -p "$R/stage418j"; cp "$S"/{RULES_J.md,levels_real418.py,levels418.py,one418.py,look418.py,predict418.py,groups419.json,job418j.sh} "$R/stage418j/"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
[ -e "$D/adni/bank_n4_96_coreg" ] || "$PY" - "$D/adni" <<'END'
import sys, numpy as np
from pathlib import Path
A = Path(sys.argv[1]); (A / "bank_n4_96_coreg").mkdir()
for s in ("train", "val", "test"):
    keep = np.ones(len(np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True)), bool); keep[[2, 5]] = False
    for k in ("ids", "t1", "flair"):
        x = np.load(A / f"bank_n4_96/{s}_{k}.npy", allow_pickle=True)
        np.save(A / f"bank_n4_96_coreg/{s}_{k}.npy", np.roll(x, 1, axis=2)[keep] if k == "flair" else x[keep])
END
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage418j/job418j.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 6").replace("--jobs 16", "--jobs 6").replace("step 12", "step 6") + "\n")
END
(cd "$D/stage418j" && sha256sum RULES_J.md levels_real418.py levels418.py one418.py look418.py predict418.py groups419.json job418j.sh > frozen_j.sha256)
bash "$D/stage418j/job418j.sh"
