#!/bin/bash
# Small synthetic bank. Its first four checkpoints precede the first 50-step log.
set -eu
S=$PWD W=$1 D=out/burden_feasibility_20261102
cd "$W/checkout"
export PATH=$W/bin:$PATH CUDA_VISIBLE_DEVICES='' XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/mpl TRIAL462=synthetic
export PYTHONDONTWRITEBYTECODE=1
python - "$D" <<'PY'
import json, sys
from pathlib import Path
p=next((Path(sys.argv[1])/"adni/runs").glob("*own*/report.json"))
r=json.loads(p.read_text())
assert r["history"][-1]["step"]==100
for h in r["history"][1:5]:
    h["loss"]=r["history"][5]["loss"]
p.write_text(json.dumps(r))
PY
mkdir -p "$D/stage462"
cp "$S"/{train462.py,NOTES.md,job_train.sh,check.py,train.sha256,deps.sha256} "$D/stage462"
for arm in local auto; do
    bash "$D/stage462/job_train.sh" "$arm" 42 > "$W/$arm.log" 2>&1 &
done
wait
cat "$W"/{local,auto}.log
