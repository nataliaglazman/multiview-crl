#!/bin/bash
# Stage 424 (rules: causal/stage424/RULES.md), one CPU job, nothing trained.   bash out/burden_feasibility_20261102/stage424/job_cpu424.sh [F]     F: only if F was approved and sent
# The new tuning runs and the saved ones (stage 404's D; stage 353's A, B, C) read on the 180 left-out people by stage 353's reader and rule; writes adni/stage424/CHOICE_contrastive and CHOICE_autoencoder.
# Always exits 0; the last line says how it ended. After stage 404's job_cpu404.sh; written by make_jobs424.py.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage424 O=$D/adni/stage424
stop() { echo "$(date '+%F %T') CPU JOB FAILED: $*"; exit 0; }
for pair in stage424/RULES.md:1f025ba581ca stage424/tune424.py:7e4ca0bc8111 stage424/saved424.txt:378875a2dced stage353/tune353.py:bf10407b0845 stage331/graph331.py:7626005d9ff5 stage304/quick/bias304.py:cc98d4b877ca stage304/quick/both304.py:584935bd9093 \
    stage304/quick/measures.json:f6a3ac45b780 stage281/core281.py:f670bf5e227f stage281/score281.py:89e58ef37959 stage187/adni_anchors.py:da8b2c4ebbc8 \
    stage187/own_parts.py:11daf0021267 stage187/shared_measures.py:bc51d9a6b49d stage187/code_to_code.py:161ddf192cb7 stage260/score260.py:1b4d75bfdf3e \
    stage90/panel_check.py:92e7c6423f08 adni/stage105/anchors.csv:9b483b2b54c1 adni/stage138/freesurfer.csv:c121d1fd11f4 adni/bank_n4_64/manifest.csv:23f7a76184c5; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONPATH=$H:$D/stage353:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${THREADS:-8} OPENBLAS_NUM_THREADS=${THREADS:-8} MKL_NUM_THREADS=${THREADS:-8} PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') stage 424 choose on $(hostname)"
[ -e "$O/DONE_choose" ] && { echo "$(date '+%F %T') CPU JOB DONE choose (done before this start)"; exit 0; }
NEW=(E H)
if [ "${1:-}" = F ]; then
    if [ -s "$O/DONE_tune_F" ]; then NEW+=(F); elif [ -e "$O/DROPPED_F" ]; then echo "F was dropped: it does not fit the card"; else stop "tuning run F is not done"; fi
fi
for x in "${NEW[@]}"; do [ -s "$O/DONE_tune_$x" ] || stop "tuning run $x is not done"; done
for f in stage404/exports/tune_D_20000.npz stage404/choice.json stage353/exports/tune_{A,B,C}_20000.npz stage353/choice.json; do # the saved tuning runs
    sum=$(awk -v f="$f" '$1 == f {print $2}' "$H/saved424.txt")
    [ -n "$sum" ] && [ "$(sha256sum "$A/$f" 2> /dev/null | cut -c1-12)" = "$sum" ] || stop "$f is not the saved one"
done
mkdir -p "$O/logs"
INPUT=(--adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv"
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv"
    --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv")
PAIRS=(); for x in "${NEW[@]}"; do PAIRS+=("$x=$O/exports/tune_$x.npz"); done
python "$H/tune424.py" choose "$O/choice.json" --curves "$O/curves" --new "${PAIRS[@]}" --d "$A/stage404/exports/tune_D_20000.npz" --a "$A/stage353/exports/tune_A_20000.npz" \
    --b "$A/stage353/exports/tune_B_20000.npz" --c "$A/stage353/exports/tune_C_20000.npz" --saved404 "$A/stage404/choice.json" --saved353 "$A/stage353/choice.json" \
    --measures "$D/stage304/quick/measures.json" "${INPUT[@]}" > "$O/logs/choose.log" 2>&1 || stop "choose: $(tail -n 1 "$O/logs/choose.log" | cut -c1-200)"
for m in contrastive:DEF autoencoder:CH; do
    grep "^CHOICE ${m%%:*} [${m##*:}]\$" "$O/logs/choose.log" | cut -d' ' -f3 > "$O/CHOICE_${m%%:*}.part"
    [ -s "$O/CHOICE_${m%%:*}.part" ] || stop "no choice for the ${m%%:*} model"
done
grep -aqE '[0-9]{3}_S_[0-9]{3,5}' "$O/logs/choose.log" "$O/choice.json" && stop "an output holds a subject ID"
for m in contrastive autoencoder; do mv "$O/CHOICE_$m.part" "$O/CHOICE_$m"; done
grep -E '^(SAVED|SCORE|CHOICE) ' "$O/logs/choose.log"
touch "$O/DONE_choose"
echo "$(date '+%F %T') CPU JOB DONE choose"
