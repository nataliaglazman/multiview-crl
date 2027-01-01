#!/bin/bash
# Attempt M's network job on made-up scans of 32 voxels, 200 steps, killed once and started again.   bash trial_train.sh CHECKOUT_OF_L's_REHEARSAL
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); M=$1/checkout D=out/burden_feasibility_20261102; R=$M/$D; O=$R/adni/stage418n2
mkdir -p "$R/stage418n2" "$O"/{a,b,logs}; cp "$S"/{RULES_N2.md,job_train418n2.sh} "$R/stage418n2/"; cp "$S/../../stage333/whole333.py" "$R/stage333/"
for s in a b; do cp -r "$R/adni/bank_n4_96" "$O/$s/"; done; touch "$O/logs/make.done"
(cd "$R/stage418n2" && sha256sum RULES_N2.md job_train418n2.sh > frozen_n2.sha256)
cd "$M" || exit 1; export PATH=$1/bin:$PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 S418_STEPS=200 S418_EVERY=100 S418_SAVE=50 S418_REBUILD=100
J="bash $D/stage418n2/job_train418n2.sh"
setsid $J a & pid=$!
for i in $(seq 3000); do ls $D/adni/runs/*new418a*/resume.pt > /dev/null 2>&1 && break; sleep .1; done; kill -9 -- "-$pid"; echo killed
$J a; $J a | tail -n 1; $J b; $J c | tail -n 1
