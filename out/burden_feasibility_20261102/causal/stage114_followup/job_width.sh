#!/bin/bash
# Run from the cluster checkout root, one A100 job per width and seed.
set -euo pipefail
width=${1:?width required}
seed=${2:?seed required}
[[ $width == 128 || $width == 256 ]]
[[ $seed =~ ^20[1-5]$ ]]
D=out/burden_feasibility_20261102
A=$D/adni
bank=$A/bank_n4_64
label=c${width}_s${seed}
out=$A/stage114_followup/$label
name=adni_s114_followup_c${width}_20k_s${seed}
mkdir -p "$out"
exec 9>"$out/job.lock"
flock -n 9
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
test -f "$bank/manifest.csv"
test -f "$A/stage105/anchors.csv"

# Keep incomplete attempts for diagnosis. Reuse the completed training on scoring retries.
if [[ ! -f $out/completed_run ]]; then
    attempt=$(mktemp -d "$out/attempt.XXXXXXXX")
    python "$D/warm.py" "$bank" "$attempt/$name" cold 20000 2000 \
        --pool tail --t1key t1 --real --residual --jitter 2 --rotate 3 --patch-weight 0 \
        --contrastive-loss-type infonce --predict-weight 1 --code-batches 500 --code-neighbours 31 \
        --content-units "$width" --seed "$seed" > "$attempt/train.log" 2>&1
    grep -qx DONE "$attempt/train.log"
    printf '%s\n' "$attempt/$name" > "$out/completed_run.tmp"
    mv "$out/completed_run.tmp" "$out/completed_run"
fi
run=$(< "$out/completed_run")
python "$D/stage90/adni_width.py" export "$out/exports" "$run"
report=$(mktemp -d "$out/score.XXXXXXXX")
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python "$D/stage109/adni_twonn.py" score "$report/twonn.json" --manifest "$bank/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --codes "$label=$out/exports/$name.npz"
mv "$report/twonn.json" "$out/twonn.json"
