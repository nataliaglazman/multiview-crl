#!/bin/bash
# Stage 368, one CPU job after training (rules: causal/stage368/NOTES.md): joins the codes, reads them in three processes, writes aggregates only.
# Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage368 S=$D/stage368/score368.py L=$D/adni/stage368/logs
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage368/score368.py:aefa7002cd3c stage330/score330.py:978d393ab05b stage317/plain317.py:86b931499eba stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f \
    stage260/score260.py:1b4d75bfdf3e stage187/own_parts.py:11daf0021267 stage187/adni_anchors.py:da8b2c4ebbc8 stage187/shared_measures.py:bc51d9a6b49d; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export PYTHONPATH=$D/stage368:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
echo "$(date '+%F %T') START stage 368's scoring on $(hostname)"
threads 5
python "$S" join "$A" > "$L/join.log" 2>&1 && grep -q '^JOINED' "$L/join.log" || stop "join: $(tail -n 1 "$L/join.log" | cut -c1-200)"
tables=(--anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
for i in 0 1 2; do python "$S" score "$O/score.json" "$A" --part "$i/3" "${tables[@]}" > "$L/read$i.log" 2>&1 & done
wait
python "$S" score "$O/score.json" "$A" "${tables[@]}" > "$L/score.log" 2>&1 && grep -q '^SCORE' "$L/score.log" || stop "score: $(tail -n 1 "$L/score.log" | cut -c1-200)"
for f in "$O/score.json" "$L"/{join,score,read?}.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE scoring"
