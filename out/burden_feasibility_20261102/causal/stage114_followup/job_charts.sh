#!/bin/bash
# Run from the cluster checkout root. Each original Stage 114 parent gets one job.
set -euo pipefail
seed=${1:?seed required}
[[ $seed == 42 || $seed == 1 || $seed == 2 ]]
D=out/burden_feasibility_20261102
A=$D/adni
scripts=$D/stage114_followup
name=adni_codebatch_predict1_c256_20k_s$seed
out=$A/stage114_followup/charts_s$seed
parent=$A/stage114/c256/exports/$name.npz
mkdir -p "$out"
exec 9>"$out/job.lock"
flock -n 9
export PYTHONPATH=$D/stage105:$D/stage90:$D/stage115:$D/stage112b:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
test -f "$parent"
test -f "$A/stage105/anchors.csv"
test -f "$A/bank_n4_64/manifest.csv"

# Use a fresh attempt directory so a partial export or chart cannot be reused.
attempt=$(mktemp -d "$out/attempt.XXXXXXXX")
python "$D/stage105/adni_anchors.py" floor "$attempt/floors" "$A/runs/$name"
python "$scripts/chart_retention.py" "$attempt" "$parent" "$attempt/floors/$name.npz" \
    --anchors "$A/stage105/anchors.csv" --manifest "$A/bank_n4_64/manifest.csv"
cp "$attempt/retention.txt" "$out/retention.txt.tmp"
mv "$out/retention.txt.tmp" "$out/retention.txt"
