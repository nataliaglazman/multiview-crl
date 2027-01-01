#!/bin/bash
# Attempt M's maker and scoring on the made-up people of trial418l.sh; the codes are made up (the networks have trial_train.sh).   bash trial_split.sh WORK HELD
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python; export S418_HELD=$2
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
R=$W/checkout/$D; mkdir -p "$R/stage418n2"; cp "$S"/{*.py,RULES_N2.md,groups419.json,kept245.json,job_*418n2.sh} "$R/stage418n2/"; rm "$R/stage418n2/build.py"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
for job in (D / "stage418n2/job_make418n2.sh", D / "stage418n2/job_score418n2.sh"):
    lines = job.read_text().splitlines()
    for i, x in enumerate(lines):
        if x.startswith("check $") or x.startswith("check eval"):
            _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
            if not real.exists(): lines[i] = ""; continue
            if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
            else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
    job.write_text("\n".join(lines).replace("--jobs 16", "--jobs 6").replace("step 12", "step 6") + "\n")
END
(cd "$D/stage418n2" && sha256sum RULES_N2.md *.py *.json *.sh > frozen_n2.sha256)
bash "$D/stage418n2/job_make418n2.sh"
"$PY" - "$D/adni" <<'END'
import sys, numpy as np
from pathlib import Path
A = Path(sys.argv[1]); O = A / "stage418n2"; (O / "exports").mkdir(exist_ok=True)
d = np.load(A / "stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz")
x = np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], 1)
for s, seed in (("a", 42), ("b", 1)):   # made up: the old network's codes in the split's order
    ids = [np.load(O / s / f"bank_n4_96/{k}_ids.npy") for k in ("train", "val", "test")]; at = np.cumsum([0, *map(len, ids)]); y = x[:, np.load(O / s / "local/order.npy")]
    np.savez(O / f"exports/adni_n4_96_codebatch_predict0_new418{s}_c512_20k_j1p5_aeenc_scanonly_s{seed}_step20000.npz", **{f"code_{k}": y[:, at[i]:at[i + 1]] for i, k in enumerate(("train", "val", "test"))}, **{f"ids_{k}": ids[i] for i, k in enumerate(("train", "val", "test"))})
END
bash "$D/stage418n2/job_score418n2.sh"
