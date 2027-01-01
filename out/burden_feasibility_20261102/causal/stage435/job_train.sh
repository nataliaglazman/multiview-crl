#!/bin/bash
# Run from the root of the cluster checkout. Save everything under adni/stage435.
set -euo pipefail
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage435 O=$D/adni/stage435
arm=${1:?M or R}
seed=${2:?seed}
[[ $arm =~ ^[MR]$ && $seed =~ ^(42|1|2)$ ]] || exit 2
job=$arm$seed
if test -f "$O/DONE_$job"; then echo "JOB DONE $job already"; exit 0; fi
trap 'echo "JOB FAILED $job line $LINENO" >&2' ERR
(cd "$H" && sha256sum -c --quiet prep.sha256 && sha256sum -c --quiet train.sha256)
(cd "$D/stage418p" && sha256sum -c --quiet frozen_p.sha256)
(cd "$O" && sha256sum -c --quiet scores.sha256)
(cd "$A/stage418p" && sha256sum -c --quiet targets_local.npz.sha256)
for pair in stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec adni/stage212/parcels212.npz:9d7f0db99139; do
    [[ "$(sha256sum "$D/${pair%%:*}" | cut -c1-12)" == "${pair##*:}" ]]
done
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
echo "$(date -u) START $job on $gpu"
[[ "$gpu" == *V100* ]]
export S415_BOXES=$A/stage212/parcels212.npz S435_ARM=$arm S435_SCORES=$O/scores.npz
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
bank=$A/bank_n4_96
code=$O/source/$job
mkdir -p "$code" "$O"/{logs,runs,preempted,exports,curves}
python "$H/build435.py" "$D/stage418p" "$code"
shim=out/regional_pilot_20261028/shim:.
train_path=$code:$H:$D/stage418p:$D/stage305:$D/stage90:$D:$shim
base=adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aeenc_scanonly_s$seed
name=${base/_aimlocal418/_four435${arm}_aimlocal418}
run=$O/runs/$name
log=$O/logs/$job.log
flags=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$seed" --jitter 1.5 --resume-every 1000)
test -s "$A/runs/$base/report.json"
PYTHONPATH=$train_path PY=python HEADER="$name on $gpu" bash "$D/stage301/run_resumable.sh" "$log" "$run" "$O/preempted" -- \
    python "$code/runl435.py" train "$A/stage418p/targets_local.npz" "$bank" "$run" cold 20000 1250 "${flags[@]}"
grep -qax 'DONE' "$log"
grep -qax "four-way match $arm seed $seed rows 1121" "$log"
grep -qa '^aim of stage 418: 256 numbers' "$log"
PYTHONPATH=$train_path python "$code/runl435.py" check "$run/report.json" "$log" "$A/runs/$base/report.json" "$seed" 20000 1250 "$O/curves/$job.json"
work=$(mktemp -d "$O/exports/$job.XXXXXXXX")
PYTHONPATH=$D/stage228:$D/stage90:$D:$shim python "$D/stage228/export228.py" "$work" "$run" >> "$O/logs/export_$job.log" 2>&1
python "$H/verify435.py" "$run" "$work/$name.npz" "$O/curves/$job.json"
mv "$work/$name.npz" "$O/exports/$job.npz"
date -u > "$O/DONE_$job"
echo "JOB DONE $job"
