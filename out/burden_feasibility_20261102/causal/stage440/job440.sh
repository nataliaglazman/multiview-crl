#!/bin/bash
# Stage 440, ONE CPU job (rules: RULES.md): saved codes only, nothing trained. Group results only; refuses to finish if an output holds a subject ID.
# Always exits 0 (a non-zero exit makes Run:ai start the pod again); finished steps are kept.      bash out/burden_feasibility_20261102/stage440/job440.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage440 H=$D/stage440
stop() { echo "$(date '+%F %T') JOB FAILED: $(sed -E 's/[0-9]{3}_S_[0-9]{3,5}/ID/g' <<< "$*")"; exit 0; }
for pair in stage440/RULES.md:897cde1f4426 stage440/RULES_ADD.md:6856477186ed stage440/mem440.py:05fd3e073a03 stage386/ways386.py:1f5fa78fb71e stage386/combine386.py:7a2926b949bd stage386/measures371.json:fc3a1a5683bf adni/bank_n4_64/manifest.csv:23f7a76184c5 adni/stage105/anchors.csv:9b483b2b54c1 adni/stage138/freesurfer.csv:c121d1fd11f4 stage187/adni_anchors.py:da8b2c4ebbc8 stage187/adni_confounding.py:d63605f56b51 stage187/code_to_code.py:161ddf192cb7 stage187/measure_names.json:f77dc4947c20 stage187/own_parts.py:11daf0021267 stage187/shared_measures.py:bc51d9a6b49d stage251/score251.py:ed7f0c2d2c2e stage260/score260.py:1b4d75bfdf3e stage281/core281.py:f670bf5e227f stage281/score281.py:89e58ef37959 stage304/quick/both304.py:584935bd9093 stage90/panel_check.py:92e7c6423f08 stage222/memorisation.py:ae0cecd5ed06 stage222/seed_stability.py:daf32adad324 adni/stage404/exports/final_s42_20000.npz:27af9ec65fd5 adni/stage404/exports/final_s1_20000.npz:947c06e97992 adni/stage404/exports/final_s2_20000.npz:91df82ddcfa4 adni/stage353/exports/final_s42_40000.npz:83002e4d6751 adni/stage353/exports/final_s1_40000.npz:216469a0f975 adni/stage353/exports/final_s2_40000.npz:7ffb52cc6255 adni/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz:8f8d0ba8fc6c adni/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz:f0a165c58f89 adni/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz:e36dc258eb2e adni/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s42_step8k.npz:29212ee9aaf6 adni/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step16k.npz:0dd3c0132ad9 adni/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s2_step8k.npz:2de3e93819fb adni/stage290/exports/adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s42_step44k.npz:aef4638617d3 adni/stage290/exports/adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s1_step46k.npz:17f3e55914da adni/stage290/exports/adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s2_step38k.npz:b49a162e3853 adni/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42_step16k.npz:8692c5af8675 adni/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s1_step10k.npz:2a2a2f66e123 adni/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s2_step12k.npz:3a5f6d91ff55 adni/stage290/exports/adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s42_step48k.npz:c130c5ab33d2 adni/stage290/exports/adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s1_step48k.npz:a7cb7939df46 adni/stage290/exports/adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s2_step46k.npz:53f2f06070a2; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$H:$D/stage386:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
IN=(--adni "$A" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" --jobs 8)
mkdir -p "$O/logs"
echo "$(date '+%F %T') START stage 440 on $(hostname); rules $(sha256sum "$H/RULES.md" | cut -c1-64), additions $(sha256sum "$H/RULES_ADD.md" | cut -c1-12)"
step() { # NAME FILE ARGS...
    local name=$1 file=$2; shift 2
    [ -s "$file" ] && { echo "$name was done before"; return 0; }
    python "$H/mem440.py" "$name" "$file" "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-200)"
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
