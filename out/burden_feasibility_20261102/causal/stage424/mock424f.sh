#!/bin/bash
# Stage 424: mock424.sh's last part. Under the lab PC's 1.4 GB share batch 256 does not fit even the small made-up scans, so F's run is made here on the processor, in mock424.sh's folder; then the choice with F
# among the set-ups, and check_mock424.py.   bash mock424f.sh WORK - -
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 CODE=$2 BANK=$3
[ -d "$W/checkout" ] || { echo "run mock424.sh first"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 S424_CAP=${S424_CAP:-1.4}
M=$W/checkout R=$W/checkout/$D
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage424; 
export PATH=$W/bin:$PATH S353_TUNE_STEPS=100 S353_STEPS=100 S353_EXPORTS=100
for s in S353 S404 S424; do export ${s}_EVERY=50 ${s}_SAVE=10 ${s}_REBUILD=20 ${s}_PAUSE=1 ${s}_STEPS=100; done
export S424_LONG=100 S424_LOOK=1
SHIM=out/regional_pilot_20261028/shim:.
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5)
last() { tail -n 1 | cut -c21-290; }
job() { bash "$D/stage424/job_train424.sh" "$@" 2>&1; }

mkdir -p "$W/noF2"; mv "$O"/{DONE_choose,choice.json,CHOICE_contrastive,CHOICE_autoencoder,DROPPED_F} "$W/noF2/"; mv "$O"/runs/*b256* "$O"/logs/*b256* "$O"/seconds_tune_F "$W/noF2/" 2> /dev/null
echo "== F on the processor"
# a stop in the middle, as for E and H
export CUDA_VISIBLE_DEVICES=""
setsid bash "$D/stage424/job_train424.sh" tune F 42 30000 > "$W/F.log" 2>&1 & pid=$!
run=$O/runs/adni_n4_96_s424tune_codebatch_b256_predict0_c512_20k_j1p5_aeenc_scanonly_s42
until [ -e "$run/model_00050.pt" ] || ! kill -0 $pid 2> /dev/null; do sleep 1; done
pkill -9 -s $pid; wait $pid 2> /dev/null; echo "stopped F; saves: $(ls "$run/resume.pt" 2> /dev/null | wc -l)"
job tune F 42 30000 | grep "JOB\|trained" | grep -v START | cut -c1-330; echo "resume lines in F's log: $(grep -ac '^resumed at step' "$O/logs/$(basename "$run").log")"
unset CUDA_VISIBLE_DEVICES
bash "$D/stage424/job_cpu424.sh" F | cut -c1-270
"$PY" "$C/stage424/check_mock424.py" "$O" "$A" "$W"
