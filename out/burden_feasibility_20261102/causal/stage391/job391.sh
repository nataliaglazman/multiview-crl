#!/bin/bash
# Stage 391, ONE CPU job (rules: RULES.md): saved codes only, nothing trained. Group results only; refuses to finish if an output holds a subject ID.
# Always exits 0 (a non-zero exit makes Run:ai start the pod again); finished steps are kept.      bash out/burden_feasibility_20261102/stage391/job391.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage391 H=$D/stage391
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage391/RULES.md:9a3c36e1699f stage391/mem391.py:d60c34ac3134 stage386/ways386.py:1f5fa78fb71e stage386/combine386.py:7a2926b949bd stage386/measures371.json:fc3a1a5683bf adni/bank_n4_64/manifest.csv:23f7a76184c5 adni/stage105/anchors.csv:9b483b2b54c1 adni/stage138/freesurfer.csv:c121d1fd11f4 stage187/adni_anchors.py:da8b2c4ebbc8 stage187/adni_confounding.py:d63605f56b51 stage187/code_to_code.py:161ddf192cb7 stage187/measure_names.json:f77dc4947c20 stage187/own_parts.py:11daf0021267 stage187/shared_measures.py:bc51d9a6b49d stage251/score251.py:ed7f0c2d2c2e stage260/score260.py:1b4d75bfdf3e stage281/core281.py:f670bf5e227f stage281/score281.py:89e58ef37959 stage304/quick/both304.py:584935bd9093 stage90/panel_check.py:92e7c6423f08 stage222/memorisation.py:ae0cecd5ed06 stage222/seed_stability.py:daf32adad324; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$H:$D/stage386:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
IN=(--adni "$A" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" --jobs 8)
mkdir -p "$O/logs"
echo "$(date '+%F %T') START stage 391 on $(hostname); rules $(sha256sum "$H/RULES.md" | cut -c1-64)"
step() { # NAME FILE ARGS...
    local name=$1 file=$2; shift 2
    [ -s "$file" ] && { echo "$name was done before"; return 0; }
    python "$H/mem391.py" "$name" "$file" "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-200)"
    [ -s "$file" ] || stop "$name wrote nothing"
    echo "$(date '+%F %T') $name done"; grep -E '^(MEMORISED|READ|RECOUNT)' "$O/logs/$name.log"
}
step memorise "$O/memorise.json" "${IN[@]}"
step read "$O/read.json" "${IN[@]}"
step recount "$O/recount.json" --saved "$O/read.json" "${IN[@]}"
step rule "$O/rule.txt" --saved "$O/read.json" --mem "$O/memorise.json" --recount "$O/recount.json"
for f in "$O"/*.json "$O"/*.txt "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE"
