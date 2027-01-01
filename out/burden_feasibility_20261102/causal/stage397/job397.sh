#!/bin/bash
# Stage 397, ONE CPU job (rules: RULES.md). Linear maps on saved 2 mm scans; nothing is trained on a graphics card. Group results in adni/stage397/result.json; what holds people stays in adni/stage397/parts on the cluster.
# Always exits 0; the last line says how it ended. A pod that Run:ai moves goes on from the finished regions; more than three starts, or 6 hours in all, and it stops.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage397 S=$D/stage397
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
grep -q 'JOB DONE\|JOB FAILED' "$A/logs/stage397.log" 2> /dev/null && { tail -n 1 "$A/logs/stage397.log"; exit 0; }
(cd "$S" && sha256sum -c --quiet sent.sha256) || stop "a file is not the tested one"
[ -s "$O/began" ] || date +%s > "$O/began"
echo start >> "$O/starts"; [ "$(wc -l < "$O/starts")" -le 3 ] || stop "started more than three times"
left=$((21600 - $(date +%s) + $(cat "$O/began"))); [ "$left" -gt 60 ] || stop "six hours are over"
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/bank_n4_64/manifest.csv 23f7a76184c5
check $D/stage187/own_parts.py 11daf0021267
check $D/stage187/shared_measures.py bc51d9a6b49d
check $D/stage187/adni_anchors.py da8b2c4ebbc8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
export PYTHONPATH=$S:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
echo "$(date '+%F %T') START stage 397 on $(hostname); rules $(sha256sum "$S/RULES.md" | cut -c1-16)"
timeout "$left" python "$S/pair397.py" real "$O/result.json" "$O/parts" --adni "$A" --jobs 3 2>&1 || stop "pair397.py"
timeout 3600 python "$S/recount397.py" "$O/result.json" "$O/parts" 2>&1 || stop "the recount differs"
grep -aqE '[0-9]{3}_S_[0-9]{3,5}' "$O/result.json" "$A/logs/stage397.log" && stop "an output holds a subject ID"
echo "$(date '+%F %T') JOB DONE"
