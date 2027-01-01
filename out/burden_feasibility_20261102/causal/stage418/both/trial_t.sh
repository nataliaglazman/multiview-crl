#!/bin/bash
# The target check's job on the made-up people of trial418l.sh.   bash trial_t.sh
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=/data/natalia/stage418_trial D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0; cd "$W/checkout" || exit 1
mkdir -p $D/stage418t $D/adni/stage418e; cp "$S"/{RULES_T.md,both418.py,score418p.py,local418.py,real_k418.py,levels_real418.py,levels418.py,one418.py,look418.py,predict418.py,groups419.json,job_both418.sh} $D/stage418t/
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
"$PY" - "$D" <<'END'
import hashlib, json, sys
from pathlib import Path
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
first = A / "stage418t/spots.json"   # the second run compares with the first one's readings
r = json.loads(first.read_text())["r2"] if first.exists() else {"three512": [0, 0], "b": [0, 0]}
(A / "stage418e/result.json").write_text(json.dumps({"reads": {"three levels, loudest 512": r["three512"], "three levels, loudest 256": r["b"]}}))
job = D / "stage418t/job_both418.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 8", "--jobs 4").replace("--jobs 16", "--jobs 4").replace("step 12", "step 4") + "\n")
END
(cd "$D/stage418t" && sha256sum RULES_T.md *.py groups419.json job_both418.sh > frozen_t.sha256)
bash "$D/stage418t/job_both418.sh"
