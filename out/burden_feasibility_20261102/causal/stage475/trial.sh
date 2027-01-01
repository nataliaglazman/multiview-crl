#!/bin/bash
set -euo pipefail
W=$1 D=out/burden_feasibility_20261102
H=$W/checkout/$D/stage475
mkdir -p "$H"
cp NOTES.md gradients475.py job_probe.sh probe.sha256 train475.py job_train.sh train.sha256 "$H"
cd "$W/checkout"
export PATH=$W/bin:$PATH CUDA_VISIBLE_DEVICES='' XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/mpl TRIAL475=synthetic
for x in 0 2; do bash "$H/job_train.sh" "$x" 42 > "$W/x$x.log" 2>&1 & done
bash "$H/job_probe.sh" > "$W/probe.log" 2>&1
wait
for x in 0 2; do grep "JOB DONE" "$W/x$x.log"; done
grep "PROBE DONE" "$W/probe.log"
