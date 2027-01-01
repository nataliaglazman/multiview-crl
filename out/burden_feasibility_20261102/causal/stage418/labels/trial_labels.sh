#!/bin/bash
# Yardstick 3 rehearsed: the network on made-up scans of 32 voxels, killed once; then the scoring on the made-up people of trial418l.sh with a made-up code.   bash trial_labels.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
F="RULES_Y.md labels418.py aside418.py detail192.py local418.py real_k418.py levels_real418.py levels418.py one418.py look418.py predict418.py groups419.json kept245.json job_train418y.sh job_score418y.sh"
R=$W/l3s/checkout/$D; mkdir -p "$R/stage418y"; (cd "$S" && cp $F "$R/stage418y/"); (cd "$R/stage418y" && sha256sum $F > frozen_y.sha256); cp "$S/../../stage333/whole333.py" "$R/stage333/"
(cd "$W/l3s/checkout" || exit 1
 export PATH=$W/l3s/bin:$PATH CUDA_VISIBLE_DEVICES= S418_STEPS=200 S418_EVERY=50 S418_KEPT=15
 J="bash $D/stage418y/job_train418y.sh"; setsid $J & pid=$!
 for i in $(seq 3000); do [ -e $D/adni/stage418y/resume.pt ] && break; sleep .1; done; sleep 3; kill -9 -- "-$pid"; echo killed
 $J; $J | tail -n 1; grep "goes on" $D/adni/stage418y/logs/train.log)
R=$W/checkout/$D; mkdir -p "$R/stage418y"; (cd "$S" && cp $F "$R/stage418y/"); cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4 S418_KEPT=40
"$PY" - "$D" <<'END' || exit 1
import hashlib, json, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]; O = A / "stage418y"; O.mkdir(exist_ok=True)
job = D / "stage418y/job_score418y.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 16", "--jobs 5").replace("step 12", "step 5") + "\n")
d = np.load(A / "stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz")
np.savez(O / "codes.npz", **{k: d[k] for k in d.files if k != "meta"})
with np.load(A / "stage384/local/people.npz") as p: y, held = p["y"].astype(float), p["held"].astype(bool)
at = np.flatnonzero(~held); out = np.sort(np.random.default_rng(418).permutation(at)[:40])
np.savez(O / "says.npz", says=np.nan_to_num(y) + np.random.default_rng(0).normal(size=y.shape) * np.nanstd(y, 0), fit=np.setdiff1d(at, out), out=out)
(O / "history.json").write_text(json.dumps({"history": [{"step": 0, "kept out": 1.0, "fitted on": 1.0}], "the step that counts": 0}))
END
(cd "$D/stage418y" && sha256sum $F > frozen_y.sha256)
bash "$D/stage418y/job_score418y.sh"
