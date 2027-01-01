#!/bin/bash
# Stage 353 (rules: causal/stage353/NOTES.md), one CPU job, nothing trained.   bash out/burden_feasibility_20261102/stage353/job_cpu353.sh prep|choose
# prep: the tuning scans. choose: the three tuning runs read on the 180 left-out people; writes adni/stage353/CHOICE. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage353 O=$D/adni/stage353
stop() { echo "$(date '+%F %T') CPU JOB FAILED: $*"; exit 0; }
WHAT=${1:-}
case "$WHAT" in prep | choose) ;; *) stop "no such job: $WHAT" ;; esac
for pair in stage353/tune353.py:bf10407b0845 stage331/graph331.py:7626005d9ff5 stage304/quick/bias304.py:cc98d4b877ca stage304/quick/both304.py:584935bd9093 \
    stage304/quick/measures.json:f6a3ac45b780 stage281/core281.py:f670bf5e227f stage281/score281.py:89e58ef37959 stage187/adni_anchors.py:da8b2c4ebbc8 \
    stage187/own_parts.py:11daf0021267 stage187/shared_measures.py:bc51d9a6b49d stage187/code_to_code.py:161ddf192cb7 stage260/score260.py:1b4d75bfdf3e \
    stage90/panel_check.py:92e7c6423f08 adni/stage105/anchors.csv:9b483b2b54c1 adni/stage138/freesurfer.csv:c121d1fd11f4 adni/bank_n4_64/manifest.csv:23f7a76184c5; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONPATH=$H:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${THREADS:-8} OPENBLAS_NUM_THREADS=${THREADS:-8} MKL_NUM_THREADS=${THREADS:-8} PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') stage 353 $WHAT on $(hostname)"
[ -e "$O/DONE_$WHAT" ] && { echo "$(date '+%F %T') CPU JOB DONE $WHAT (done before this start)"; exit 0; }
mkdir -p "$O/logs"
INPUT=(--adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv"
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv"
    --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv")
if [ "$WHAT" = prep ]; then
    python "$H/tune353.py" prep "$A/bank_n4_96" "$O/s353_tune" "${INPUT[@]}" > "$O/logs/prep.log" 2>&1 || stop "prep: $(tail -n 1 "$O/logs/prep.log" | cut -c1-200)"
else
    n=${S353_TUNE_STEPS:-20000}
    python "$H/tune353.py" choose "$O/choice.json" --curves "$O/curves" --exports "$O/exports/tune_A_$n.npz" "$O/exports/tune_B_$n.npz" "$O/exports/tune_C_$n.npz" \
        --measures "$D/stage304/quick/measures.json" "${INPUT[@]}" > "$O/logs/choose.log" 2>&1 || stop "choose: $(tail -n 1 "$O/logs/choose.log" | cut -c1-200)"
    grep '^CHOICE [ABC]$' "$O/logs/choose.log" | cut -d' ' -f2 > "$O/CHOICE.part"
    [ -s "$O/CHOICE.part" ] || stop "no choice"
    mv "$O/CHOICE.part" "$O/CHOICE"
fi
grep -aqE '[0-9]{3}_S_[0-9]{3,5}' "$O/logs/$WHAT.log" && stop "the log holds a subject ID"
grep -E '^(PREP|SCORE|CHOICE) ' "$O/logs/$WHAT.log"
touch "$O/DONE_$WHAT"
echo "$(date '+%F %T') CPU JOB DONE $WHAT"
