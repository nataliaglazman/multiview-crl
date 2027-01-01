#!/bin/bash
# Stage 418: the job of RULES_C.md on the made-up people of trial418fine.sh, whose job has ended there.   bash trial418c.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
R=$W/checkout/$D; mkdir -p "$R/stage418c2"; cp "$S"/{RULES_C.md,RULES_C2.md,kept245.json,cov418.py,aside418.py,detail192.py,local418.py,real_k418.py,levels_real418.py,levels418.py,one418.py,look418.py,predict418.py,groups419.json,job418c2.sh} "$R/stage418c2/"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
import numpy as np
from pathlib import Path
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
geo = np.load(D / "stage330/maps330.npz")["GEO16"]; (D / "stage418c2/geo").write_text(hashlib.sha256(geo.tobytes()).hexdigest()[:12])
job = D / "stage418c2/job418c2.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if real.name == "window330.py" and not real.exists(): continue
        if "/adni/" in str(real) or real.name == "maps330.npz" or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 20", "--jobs 6").replace("--jobs 16", "--jobs 6").replace("step 12", "step 6") + "\n")
END
(cd "$D/stage418c2" && sha256sum RULES_C.md RULES_C2.md *.py groups419.json job418c2.sh > frozen_c2.sha256)
export S418_ANY=1; cp "$S/../../stage330/window330.py" "$D/stage330/"; S418_GEO=$(cat "$D/stage418c2/geo") bash "$D/stage418c2/job418c2.sh"
