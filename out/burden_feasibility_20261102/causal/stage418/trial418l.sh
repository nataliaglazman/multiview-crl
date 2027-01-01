#!/bin/bash
# Stage 418: the job of RULES_LOCAL.md on the made-up people of trial418j.sh, whose job has ended there.   bash trial418j.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
R=$W/checkout/$D; mkdir -p "$R/stage418l"; cp "$S"/{RULES_LOCAL.md,local418.py,real_k418.py,levels_real418.py,levels418.py,one418.py,look418.py,predict418.py,groups419.json,job418l.sh} "$R/stage418l/"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
"$PY" "$S/trial418l_tables.py" "$D/adni" || exit 1
mkdir -p "$D/adni/stage415"/{exports,parts,bias_run/bias}
"$PY" - "$D/adni" <<'END'
import sys, numpy as np
from pathlib import Path
A = Path(sys.argv[1]); f = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
for s, o in ((42, 1), (1, 2), (2, 42)):   # made-up: stage 415's codes are the contrastive ones of another seed, whose readings and bias are known
    new = A / "stage415/exports" / f.format("small256w4_", s); new.unlink(missing_ok=True); new.symlink_to((A / "stage333/exports" / f.format("", o)).resolve())
    np.savez(A / f"stage415/parts/me{s}.npz", **{h: np.load(A / f"stage418j/reads/c{o}_{h}.npy")[:, :253] for h in ("T1", "FLAIR", "side")})
    (A / f"stage415/bias_run/bias/me{s}_0_side.npz").write_bytes((A / f"stage418j/bias/c{o}_0_side.npz").read_bytes())
END
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage418l/job418l.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 6").replace("--jobs 16", "--jobs 6").replace("step 12", "step 6") + "\n")
END
(cd "$D/stage418l" && sha256sum RULES_LOCAL.md local418.py real_k418.py levels_real418.py levels418.py one418.py look418.py predict418.py groups419.json job418l.sh > frozen_l.sha256)
bash "$D/stage418l/job418l.sh"
