#!/bin/bash
# RULES_N3.md's scorer on the made-up people of trial_split.sh; the new codes are made up.   bash trial_score.sh WORK HELD
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python; export S418_HELD=$2
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
R=$W/checkout/$D; mkdir -p "$R/stage418n3s" "$R/adni/stage418n3/exports"; cp "$S"/{*.py,RULES_N3.md,groups419.json,kept245.json,job_score418n3.sh} "$R/stage418n3s/"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage418n3s/job_score418n3.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 16", "--jobs 6").replace("step 4", "step 4") + "\n")
rng = np.random.default_rng(4)
for s, seed in (("a", 42), ("b", 1)):
    name = "adni_n4_96_codebatch_predict0_{}new418%s_c512_20k_j1p5_aeenc_scanonly_s%d_step20000.npz" % (s, seed)
    d = dict(np.load(A / "stage418n2/exports" / name.format("")))
    with np.load(A / f"stage418n2/{s}/local/people.npz") as p: y, rows = p["y"], p["rows"]
    n, z = sum(d[f"code_{k}"].shape[1] for k in ("train", "val", "test")), (y - y.mean(0)) / y.std(0)
    add = np.zeros((n, 60)); add[rows] = z[:, :60]; at = 0
    for k in ("train", "val", "test"):   # the new codes hold sixty measures more
        m = d[f"code_{k}"].shape[1]; d[f"code_{k}"] = d[f"code_{k}"].copy(); d[f"code_{k}"][:, :, :60] += (3 * d[f"code_{k}"].std() * add[at:at + m]).astype(np.float32); at += m
    np.savez(A / "stage418n3/exports" / name.format("aimlocal418_small256w0_"), **d)
END
(cd "$D/stage418n3s" && sha256sum RULES_N3.md *.py *.json job_score418n3.sh > frozen_n3s.sha256)
bash "$D/stage418n3s/job_score418n3.sh"
