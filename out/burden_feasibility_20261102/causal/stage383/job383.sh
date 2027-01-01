#!/bin/bash
# Stage 383, one CPU job (rules: rules_frozen.md): reads the saved codes, scores, recounts. Group results only. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage383 H=$D/stage383
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage383/hippo383.py:22c2a9d95325 stage383/recount383.py:db19006cd5fd stage383/codes328.json:1707afa15d5f stage383/saved383.json:60ea219fc2c1 stage304/quick/both304.py:584935bd9093 stage281/score281.py:89e58ef37959 stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e stage251/score251.py:ed7f0c2d2c2e stage187/adni_anchors.py:da8b2c4ebbc8 stage187/code_to_code.py:161ddf192cb7 stage187/own_parts.py:11daf0021267 stage187/shared_measures.py:bc51d9a6b49d stage187/adni_confounding.py:d63605f56b51 stage90/panel_check.py:92e7c6423f08 adni/stage105/anchors.csv:9b483b2b54c1 adni/stage138/freesurfer.csv:c121d1fd11f4 adni/bank_n4_64/manifest.csv:23f7a76184c5 adni/stage112b/demographics.csv:143cb4c6fccb; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export PYTHONPATH=$H:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
tables=(--adni "$A" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
echo "$(date '+%F %T') START stage 383 on $(hostname)"
python "$H/hippo383.py" score "$O/score.json" --jobs 8 "${tables[@]}" > "$O/score.log" 2>&1 && grep -q '^SCORED' "$O/score.log" || stop "score: $(tail -n 1 "$O/score.log" | cut -c1-200)"
echo "$(date '+%F %T') scored"
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 python "$H/recount383.py" "$O/recount.json" "$O/score.json" "${tables[@]}" > "$O/recount.log" 2>&1 && grep -q '^RECOUNTED' "$O/recount.log" || stop "recount: $(tail -n 1 "$O/recount.log" | cut -c1-200)"
for f in "$O"/*.json "$O"/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE"
