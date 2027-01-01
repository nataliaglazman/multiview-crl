#!/bin/bash
set -eu
S=$PWD W=$1 D=out/burden_feasibility_20261102
export PATH=$W/bin:$PATH TRIAL470=synthetic CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/mpl
cd "$W/checkout"
mkdir -p "$D/stage470"
cp "$S"/{NOTES.md,build.py,train470.py,check.py,export_check.py,job.sh,deps.sha256,train.sha256} "$D/stage470/"
for arm in pair local; do
    bash "$D/stage470/job.sh" "$arm" 42 > "$W/$arm.log" 2>&1 &
done
wait
cat "$W"/{pair,local}.log
grep -q "JOB DONE" "$W/pair.log" && grep -q "JOB DONE" "$W/local.log"
