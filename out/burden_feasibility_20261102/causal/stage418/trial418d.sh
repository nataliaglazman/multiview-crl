#!/bin/bash
# Stage 418, attempt D: the job itself on made-up people, beside stage 406's made-up world (linked, not changed). The step "tables" is left out: it needs real tables.   bash trial418d.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 OLD=/data/natalia/stage406_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
if [ ! -e "$W/ready" ]; then
    [ ! -e "$W" ] || { echo "$W exists"; exit 1; }
    mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
    R=$W/checkout/$D; mkdir -p "$R"/{stage409b,stage410,stage364,stage355,stage345,stage343,stage340,stage222}
    cp "$S"/../stage409/layers409.py "$R/stage409b/"; cp "$S"/../stage410/{adni410.py,core410.py,measures371.json} "$R/stage410/"
    for s in 355 345 343 340 330 222 384; do cp --remove-destination "$S"/../stage$s/*.py "$R/stage$s/"; done
    cp --remove-destination "$S/../stage406/read406.py" "$R/stage406/"
    cp --remove-destination "$S/../stage304/quick/bias304.py" "$R/stage304/quick/"; sed -i -E 's/^K = [0-9]+/K = 20/' "$R/stage304/quick/bias304.py"
    printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
fi
R=$W/checkout/$D; mkdir -p "$R/stage418d"; cp "$S"/{RULES_D2.md,real418.py,look418.py,predict418.py,groups419.json,job418d.sh,mock418d.py} "$R/stage418d/"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH A=$D/adni OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S418_MOCK=1 S409_TRAIN=250 S409_PROCS=4
if [ ! -e "$W/ready" ]; then
    P=$(grep '^export PYTHONPATH' "$R/stage418d/job418d.sh" | sed 's/export PYTHONPATH=//'); H=$D/stage418d; P=$(eval echo "$P")
    PYTHONPATH=$P python "$D/stage418d/mock418d.py" . || exit 1
    (cd "$D/adni/stage355" && sha256sum bank_spots32/*) > "$D/stage364/banks.sha256"; touch "$W/ready"
fi
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage418d/job418d.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)))
        if not real.exists(): print("not in the made-up world:", path); lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 6").replace("--jobs 16", "--jobs 6").replace("step 12", "step 6") + "\n")
END
(cd "$D/stage418d" && sha256sum RULES_D2.md real418.py look418.py predict418.py groups419.json job418d.sh > frozen_d.sha256)
bash "$D/stage418d/job418d.sh"
