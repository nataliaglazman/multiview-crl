#!/bin/bash
# Stage 390, ONE CPU job (rules: RULES.md): reads the saved whole-brain codes, repeats stage 313's readings, then the one reader. Nothing is trained.
# Group results only; refuses to finish if an output holds a subject ID. Always exits 0; the last line says how it ended. A restarted pod keeps finished steps.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage390 H=$D/stage390 JOBS=8
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage390/RULES.md:d801df0e6f9b stage390/join390.py:422e213ce500 stage390/ways386.py:1f5fa78fb71e stage390/codes390.json:7b22e8b82b4d stage390/measures371.json:fc3a1a5683bf adni/bank_n4_64/manifest.csv:23f7a76184c5 adni/stage105/anchors.csv:9b483b2b54c1 adni/stage138/freesurfer.csv:c121d1fd11f4 stage187/adni_anchors.py:da8b2c4ebbc8 stage187/adni_confounding.py:d63605f56b51 stage187/code_to_code.py:161ddf192cb7 stage187/measure_names.json:f77dc4947c20 stage187/own_parts.py:11daf0021267 stage187/shared_measures.py:bc51d9a6b49d stage251/score251.py:ed7f0c2d2c2e stage260/score260.py:1b4d75bfdf3e stage281/core281.py:f670bf5e227f stage281/score281.py:89e58ef37959 stage304/quick/both304.py:584935bd9093 stage90/panel_check.py:92e7c6423f08; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$H:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
IN=(--adni "$A" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" --jobs $JOBS)
mkdir -p "$O/logs"; echo "$(date '+%F %T') START stage 390"
[ -s "$O/gate.json" ] || python "$H/join390.py" gate "$O/gate.json" "${IN[@]}" > "$O/logs/gate.log" 2>&1 || stop "gate: $(tail -n 1 "$O/logs/gate.log" | cut -c1-200)"
echo "$(date '+%F %T') gate done"
[ -s "$O/read.npz" ] || python "$H/join390.py" read "$O/read.npz" --gate "$O/gate.json" "${IN[@]}" > "$O/logs/read.log" 2>&1 || stop "read: $(tail -n 1 "$O/logs/read.log" | cut -c1-200)"
echo "$(date '+%F %T') read done"
python "$H/join390.py" rule "$O/gate.json" "$O/read.npz" --out "$O/rule.txt" --json "$O/result.json" > "$O/logs/rule.log" 2>&1 || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
for f in "$O"/*.json "$O"/*.txt "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE"
