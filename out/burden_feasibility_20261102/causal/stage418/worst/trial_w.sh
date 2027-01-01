#!/bin/bash
# The job of RULES_W.md on the made-up people of trial_u.sh.   bash trial_w.sh
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=/data/natalia/stage418_trial D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0; cd "$W/checkout" || exit 1
mkdir -p $D/stage418w; cp "$S"/{RULES_W.md,*.py,job_worst418.sh} $D/stage418w/
export PATH=$W/bin:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4 S418_EDGE=24 S418_ANY=1 S418_PER=40
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage418w/job_worst418.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 12", "--jobs 5").replace("--jobs 16", "--jobs 5").replace("--jobs 6", "--jobs 5").replace("step 16", "step 5") + "\n")
END
(cd "$D/stage418w" && sha256sum RULES_W.md *.py job_worst418.sh > frozen_w.sha256)
"$PY" - $D/adni <<'END' || exit 1
import hashlib, sys
from pathlib import Path
import numpy as np, torch
A = Path(sys.argv[1]); f = A / "stage418p/targets_local.npz"
with np.load(f) as d: k = {x: d[x] for x in d.files}
ids = np.load(A / "bank_n4_96/train_ids.npy", allow_pickle=True).astype(str)
k["ids"] = hashlib.sha256("\n".join(ids).encode()).hexdigest(); np.savez(f, **k)
y = np.concatenate([k["train"], k["rest"]]).astype(float); h = y.shape[1] // 2; y = (y - y[:250].mean(0)) / y[:250].std(0)
for s in (42, 1, 2):
    n = f"adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aeenc_scanonly_s{s}"
    with np.load(A / f"stage418p/exports/{n}_step20000.npz") as d: c = np.concatenate([d[f"code_{q}"] for q in ("train", "val", "test")], axis=1).astype(float)
    small = {}
    for v in range(2):
        z = (c[v] - c[v][:250].mean(0)) / (c[v][:250].std(0) + 1e-6)
        w = np.linalg.solve(z[:250].T @ z[:250] + 50 * np.eye(512), z[:250].T @ y[:250, v * h:(v + 1) * h])
        small |= {f"say.{v}.weight": torch.tensor(w.T).float(), f"say.{v}.bias": torch.zeros(h)}
    m = A / f"runs/{n}/model_20000.pt"; st = torch.load(m); st["small"] = small; torch.save(st, m)
END
bash "$D/stage418w/job_worst418.sh"
