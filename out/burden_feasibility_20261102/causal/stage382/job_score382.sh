#!/bin/bash
# Stage 382 (rules: causal/stage382/NOTES.md): the CPU jobs, nothing trained. Written by make_jobs382.py from job_score382.template.   bash out/burden_feasibility_20261102/stage382/job_score382.sh early|late
# early: what needs no new run (stage 364's contrastive runs and autoencoders, and stage 371's code for gate 6); prints no number. late: the three new runs, then the gates, the rules and the recount.
# The result gets its name only when every gate has passed. Always exits 0; the last line says how it ended. A job that starts again keeps the parts that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage382 H=$D/stage382
WHEN=${1:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[ "$WHEN" = early ] || [ "$WHEN" = late ] || stop "early or late, not '$WHEN'"
export T; T=$(mktemp -d) || stop "no temporary folder"  # in the pod; it goes with the pod
for pair in adni/bank_n4_64/manifest.csv:23f7a76184c5 adni/stage105/anchors.csv:9b483b2b54c1 adni/stage115/vendor/causallearn/search/ConstraintBased/PC.py:c2f4736f4c2f adni/stage115/vendor/causallearn/utils/PCUtils/SkeletonDiscovery.py:ef41baac36a2 adni/stage115/vendor/causallearn/utils/cit.py:0d3db1108398 \
    adni/stage138/freesurfer.csv:c121d1fd11f4 bank.py:36221d298b6e batch_price.py:ead7857f3630 code_audit.py:c969414df558 compress_code.py:a3d8aa6cd998 \
    detector.py:aefba144856e holds.py:a81934a9648d own_directions.py:7cc3ba0df049 residual.py:a77c6515dc4f stage187/added_value.py:87aa5e98256d \
    stage187/adni_anchors.py:da8b2c4ebbc8 stage187/adni_audit.py:c9dd99300fd3 stage187/adni_confounding.py:d63605f56b51 stage187/biomarker_graph.py:b1cf8e46d59c stage187/both_views.py:e936a4107855 \
    stage187/code_to_code.py:161ddf192cb7 stage187/diagnosis.py:f8d68219d7dd stage187/leftover_tests.py:51b4f2e4ca55 stage187/measure_names.json:f77dc4947c20 stage187/more_labels.py:d340517cffae \
    stage187/name_content.py:fcbf9d40fcc7 stage187/new_labels.py:44c450facc6a stage187/own_parts.py:11daf0021267 stage187/recross.py:857090ee660a stage187/shared_measures.py:bc51d9a6b49d \
    stage187/swap_tests.py:e37c6a4771c6 stage187/verify.py:2a21e3adeca0 stage187/width.py:ffd8cc89842d stage208/subfields208.py:107333f0ee06 stage251/score251.py:ed7f0c2d2c2e \
    stage260/score260.py:1b4d75bfdf3e stage281/core281.py:f670bf5e227f stage281/score281.py:89e58ef37959 stage304/quick/bias304.py:cc98d4b877ca stage304/quick/both304.py:584935bd9093 \
    stage304/quick/measures.json:f6a3ac45b780 stage305/score305.py:2eef42049537 stage318/bias318.py:eb2d752aa960 stage318/check318.py:a7fa03d81427 stage318/why318.py:35f93aa4ae4f \
    stage323/codes323.py:50e7d3a457ff stage323/ways323.py:ea50b8780fe6 stage328/codes328.json:1707afa15d5f stage328/pairs328.py:386e21a22dca stage328/sets328.json:f2f050b216f6 \
    stage330/window330.py:4ae52d88c660 stage331/check331.py:f563e5b7d1c2 stage331/graph331.py:7626005d9ff5 stage331/pc331.py:4fc3b20ba72f stage339/one339.py:4eee152d8eee \
    stage340/again340.py:f8fbf1dfc454 stage340/spot340.py:3c23bb5a72d7 stage343/spots343.py:88c5921f8e9f stage344/fair344.py:315943a53d50 stage345/recount345.py:8aac0f8b58df \
    stage345/score345.py:50ed14697e87 stage355/next355.py:36f532ef7bf4 stage355/pilot355.py:2d7a858535a8 stage355/spots355.py:c69f6529f12f stage364/score364.py:0cd6098dc7f3 \
    stage371/all371.py:0f692bf4f4da stage371/measures371.json:fc3a1a5683bf stage371/recount371.py:e8d96084bbeb stage371/rules371.md:8d3cc4fe4a5e stage90/chart_check.py:978d7496f9c3 \
    stage90/panel_check.py:92e7c6423f08 stage90/pool_check.py:2f8b736fe7ea warm.py:69506dc92387 stage382/score382.py:c08bb4293ef0 stage382/bias382.py:57212c384750 \
    stage382/recount382.py:0354bd30bbd2; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
for pair in eval/causal/latent_causal_discovery.py:f32003e50618 eval/causal/run_causal_recovery.py:5bfb00983f16 eval/causal/tabular_discovery.py:0b0a034587e9 eval/causal/tabular_scm.py:47f552f1880c; do [ "$(sha256sum "${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"; done
[ "$(for i in $(seq 0 17); do cat "$A/stage371/parts/bias_Se_side_$i.npz"; done 2> /dev/null | sha256sum | cut -c1-12)" = 6a261564fabd ] || stop "stage 371's saved parts are not the checked ones"
[ -e "$O/STOP" ] && stop "the stage was stopped"
SIDE=${S382_SIDE:-4} THREADS_READ=${S382_THREADS:-4} WIDE=${S382_WIDE:-14}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore THREADS=2
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
export READ_PATH=$H:$D/stage364:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export BIAS_PATH=$D/stage371:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export FLAGS="--adni $A --bank2 $A/bank_n4_96 --anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv --demographics $A/stage112b/demographics.csv --apoe $A/stage112b/apoe.csv --plasma $A/stage115/upenn_plasma.csv --mmse $A/stage115/mmse.csv --tables146 $A/stage146/tables --tables173 $A/stage173/tables --ashs $A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
echo "$(date '+%F %T') START stage 382, $WHEN, on $(hostname)"
[ -e "$O/DONE_$WHEN" ] && { echo "$(date '+%F %T') JOB DONE $WHEN (done before this start)"; exit 0; }
READS="con_32_s1 ae_32_s1 con_32_s2 ae_32_s2 con_32_s3 ae_32_s3"
if [ "$WHEN" = late ]; then
    READS="swap_32_s1 swap_32_s2 swap_32_s3"
    for t in $READS; do [ -e "$O/DONE_$t" ] || stop "$t is not done: no new run is read before all three are"; done
    [ -e "$O/DONE_early" ] || stop "the early part is not done"
fi
mkdir -p "$O"/{logs,parts}
threads 2
PYTHONPATH=$BIAS_PATH python "$H/bias382.py" files "$WHEN" --adni "$A" || stop "GATE 6: a code file is not the named one"
read_one() {
    [ -s "$O/parts/read_$1.npz" ] && return 0
    PYTHONPATH=$READ_PATH python "$H/score382.py" read "$T/read_$1.npz" "$1" --adni "$A" > "$O/logs/read_$1.log" 2>&1 && cp "$T/read_$1.npz" "$O/parts/.read_$1.$(hostname)" && mv "$O/parts/.read_$1.$(hostname)" "$O/parts/read_$1.npz"
}
bias_one() {  # TEST KIND HOW CHUNK
    f=$1_$2_$3_$4
    [ -s "$O/parts/$f.npz" ] && return 0
    PYTHONPATH=$BIAS_PATH python "$H/bias382.py" score "$T/$f.npz" --test "$1" --kind "$2" --how "$3" --chunk "$4" $FLAGS > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f read_one bias_one
threads "$THREADS_READ"
xargs -n 1 -P "$SIDE" bash -c 'read_one "$1"' _ <<< "$READS"
for t in $READS; do [ -s "$O/parts/read_$t.npz" ] || stop "read $t: $(tail -n 1 "$O/logs/read_$t.log" | cut -c1-200)"; done
echo "$(date '+%F %T') the drawn amount is read from every saved step"
threads 2
PYTHONPATH=$BIAS_PATH python "$H/bias382.py" list "$WHEN" > "$T/list" && [ "$(wc -l < "$T/list")" = $([ "$WHEN" = early ] && echo 144 || echo 72) ] || stop "the list of parts"
xargs -P "$WIDE" -L 1 bash -c 'bias_one "$@"' _ < "$T/list" || stop "a part of the bias failed: $(tail -q -n 1 "$O"/logs/bias_*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') the bias is counted"
clean() { [ "$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"; }
if [ "$WHEN" = early ]; then clean "$O"/logs/*.log; touch "$O/DONE_early"; echo "$(date '+%F %T') JOB DONE early"; exit 0; fi
mkdir -p "$O/hidden"
PYTHONPATH=$READ_PATH python "$H/score382.py" rule "$O/hidden/amount.json" --adni "$A" > "$O/hidden/amount.txt" 2> "$O/logs/rule.log" || stop "rule, amount: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
PYTHONPATH=$BIAS_PATH python "$H/bias382.py" rule "$O/hidden/bias.json" --adni "$A" > "$O/hidden/bias.txt" 2>> "$O/logs/rule.log" || stop "rule, bias: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
if grep -q '^NOTHING IS READ' "$O"/hidden/*.txt; then grep -h '^GATE FAILS' "$O"/hidden/*.txt; stop "a gate does not pass"; fi
# one thread a process: stage 355 saw this reader's matrix step crawl here with more
threads 1
PYTHONPATH=$READ_PATH python "$H/recount382.py" "$O/hidden/amount.json" "$O/hidden/bias.json" --adni "$A" --procs 9 > "$O/logs/recount.log" 2>&1
[ "$(tail -n 1 "$O/logs/recount.log")" = 'RECOUNT AGREES' ] || stop "GATE 7, the recount: $(tail -n 2 "$O/logs/recount.log" | tr '\n' ' ' | cut -c1-300)"
clean "$O"/hidden/* "$O"/logs/*.log "$O"/curves/*.json "$O"/match/*.json
for f in amount.json amount.txt bias.json bias.txt; do mv "$O/hidden/$f" "$O/$f"; done
touch "$O/DONE_late"
echo "$(date '+%F %T') JOB DONE late"
