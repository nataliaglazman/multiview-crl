#!/bin/bash
# The job of RULES_B.md on the made-up people of trial_u.sh.   bash trial_b.sh
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=/data/natalia/stage418_trial D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0; cd "$W/checkout" || exit 1
mkdir -p $D/stage418b; cp "$S"/{RULES_B.md,*.py,job_blind418.sh} $D/stage418b/
export PATH=$W/bin:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4 S418_EDGE=24 S418_ANY=1 S418_PER=40
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage418b/job_blind418.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 12", "--jobs 5").replace("--jobs 16", "--jobs 5").replace("--jobs 6", "--jobs 5").replace("step 16", "step 5") + "\n")
END
(cd "$D/stage418b" && sha256sum RULES_B.md *.py job_blind418.sh > frozen_b.sha256)
[ -e $D/adni/stage418p/targets_local.npz ] || (export PYTHONPATH=$(sed -n 's/^export PYTHONPATH=//p' $D/stage418b/job_blind418.sh | sed "s#\$H#$D/stage418b#g; s#\$D#$D#g; s#\$A#$D/adni#g"); "$PY" - $D/adni <<'END'
import sys
from pathlib import Path
import numpy as np
import layers409 as L, levels_real418 as J, local418 as D
A = Path(sys.argv[1]); D.K.N_FIT, x = L.N, J.scans(A, "bank_n4_96"); shape, vox = x[0].shape[1:], D.K.flat(x)
y = np.hstack([D.numbers(D.seven(at, v, shape, own=False))[:, :40] for at, v in vox])
np.savez(A / "stage418p/targets_local.npz", train=y[:L.N], rest=y[L.N:]); print("made-up targets", y.shape)
END
) || exit 1
bash "$D/stage418b/job_blind418.sh" 1
