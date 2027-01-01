#!/bin/bash
# Stage 445, last job (rules: causal/stage445/RULES.md, RULES_ADD.md), one graphics card: draws the study's scans, encodes them, runs both programs and writes one table of group results. Written by make_jobs445.py.
#   bash out/burden_feasibility_20261102/stage445/job_score445.sh
# The main rows and their checks come first; no described row is started after 38 of the 45 minutes. Everything that is done is kept if the pod starts again. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage445 O=$D/adni/stage445
LIMIT=${S445_LIMIT:-2700} LAST=${S445_LAST:-2280}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
echo "$(date '+%F %T') START stage 445, score, limit $LIMIT s, on $(hostname); gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
[ -e "$O/STOP" ] && stop "the stage was stopped"
[ -e "$O/DONE_score" ] && { echo "$(date '+%F %T') JOB DONE score (done before this start)"; exit 0; }
for s in 1 2 3; do [ -e "$O/DONE_D_s$s" ] || stop "D, seed $s, is not done: nothing is read before all three are"; done
check $A/bank_n4_64/manifest.csv 23f7a76184c5
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage115/vendor/causallearn/search/ConstraintBased/PC.py c2f4736f4c2f
check $A/stage115/vendor/causallearn/utils/PCUtils/SkeletonDiscovery.py ef41baac36a2
check $A/stage115/vendor/causallearn/utils/cit.py 0d3db1108398
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/stage355/draw/draw_flair.npz d33683eb00f6
check $A/stage355/draw/draw_t1.npz e0ca8bca21d3
check $A/stage355/place.json 8ebd35b20030
check $D/bank.py 36221d298b6e
check $D/batch_price.py ead7857f3630
check $D/code_audit.py c969414df558
check $D/compress_code.py a3d8aa6cd998
check $D/detector.py aefba144856e
check $D/holds.py a81934a9648d
check $D/own_directions.py 7cc3ba0df049
check $D/residual.py a77c6515dc4f
check $D/stage187/added_value.py 87aa5e98256d
check $D/stage187/adni_anchors.py da8b2c4ebbc8
check $D/stage187/adni_audit.py c9dd99300fd3
check $D/stage187/adni_confounding.py d63605f56b51
check $D/stage187/biomarker_graph.py b1cf8e46d59c
check $D/stage187/both_views.py e936a4107855
check $D/stage187/code_to_code.py 161ddf192cb7
check $D/stage187/diagnosis.py f8d68219d7dd
check $D/stage187/leftover_tests.py 51b4f2e4ca55
check $D/stage187/measure_names.json f77dc4947c20
check $D/stage187/more_labels.py d340517cffae
check $D/stage187/name_content.py fcbf9d40fcc7
check $D/stage187/new_labels.py 44c450facc6a
check $D/stage187/own_parts.py 11daf0021267
check $D/stage187/recross.py 857090ee660a
check $D/stage187/shared_measures.py bc51d9a6b49d
check $D/stage187/swap_tests.py e37c6a4771c6
check $D/stage187/verify.py 2a21e3adeca0
check $D/stage187/width.py ffd8cc89842d
check $D/stage208/subfields208.py 107333f0ee06
check $D/stage228/export228.py e39d2e2c8bc3
check $D/stage228/warm.py 9a37181e57fe
check $D/stage251/score251.py ed7f0c2d2c2e
check $D/stage260/score260.py 1b4d75bfdf3e
check $D/stage281/core281.py f670bf5e227f
check $D/stage281/score281.py 89e58ef37959
check $D/stage301/resume301.py da1d4f253b04
check $D/stage301/run_resumable.sh 66e1cef73170
check $D/stage301/warm.py 74919e5963e4
check $D/stage304/quick/bias304.py cc98d4b877ca
check $D/stage304/quick/both304.py 584935bd9093
check $D/stage304/quick/measures.json f6a3ac45b780
check $D/stage305/region305.py 502d51356a57
check $D/stage305/score305.py 2eef42049537
check $D/stage318/bias318.py eb2d752aa960
check $D/stage318/check318.py a7fa03d81427
check $D/stage318/why318.py 35f93aa4ae4f
check $D/stage323/codes323.py 50e7d3a457ff
check $D/stage323/ways323.py ea50b8780fe6
check $D/stage328/codes328.json 1707afa15d5f
check $D/stage328/pairs328.py 386e21a22dca
check $D/stage328/sets328.json f2f050b216f6
check $D/stage330/window330.py 4ae52d88c660
check $D/stage331/check331.py f563e5b7d1c2
check $D/stage331/graph331.py 7626005d9ff5
check $D/stage331/pc331.py 4fc3b20ba72f
check $D/stage333/whole333.py 6d8974e37ec5
check $D/stage339/one339.py 4eee152d8eee
check $D/stage340/again340.py f8fbf1dfc454
check $D/stage340/spot340.py 3c23bb5a72d7
check $D/stage343/spots343.py 88c5921f8e9f
check $D/stage344/fair344.py 315943a53d50
check $D/stage345/score345.py 50ed14697e87
check $D/stage355/next355.py 36f532ef7bf4
check $D/stage355/pilot355.py 2d7a858535a8
check $D/stage355/spots355.py c69f6529f12f
check $D/stage364/banks.sha256 d1ec770d34d4
check $D/stage371/all371.py 0f692bf4f4da
check $D/stage371/measures371.json fc3a1a5683bf
check $D/stage445/RULES.md b8fef42f03a7
check $D/stage445/RULES_ADD.md 3087b9f42896
check $D/stage445/check445.py b3b4d8737832
check $D/stage445/encode445.py 28d8c9f3a197
check $D/stage445/score445.py 01d3be8ffaf5
check $D/stage445/second445.py 102e6ef5264b
check $D/stage90/adni_width.py 04369a9e05ec
check $D/stage90/chart_check.py 978d7496f9c3
check $D/stage90/panel_check.py 92e7c6423f08
check $D/stage90/pool_check.py 2f8b736fe7ea
check $D/warm.py 69506dc92387
check eval/causal/latent_causal_discovery.py f32003e50618
check eval/causal/run_causal_recovery.py 5bfb00983f16
check eval/causal/tabular_discovery.py 0b0a034587e9
check eval/causal/tabular_scm.py 47f552f1880c
used=$(cat "$O/seconds_score" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
( while sleep 5; do echo $((used + SECONDS)) > "$O/seconds_score.new" && mv "$O/seconds_score.new" "$O/seconds_score"; done ) & look=$!
trap 'kill $look 2> /dev/null' EXIT
mkdir -p "$O"/{logs,codes,out}
THREADS=${S445_THREADS:-8}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
SHIM=out/regional_pilot_20261028/shim:.
DRAW=$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330
ENCODE=$D/stage228:$H:$DRAW:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:$SHIM
STUDY=$H:$DRAW:$D/stage371:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:$SHIM:$A/stage115/vendor
FLAGS="--adni $A --bank2 $A/bank_n4_96 --anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv --demographics $A/stage112b/demographics.csv --apoe $A/stage112b/apoe.csv --plasma $A/stage115/upenn_plasma.csv --mmse $A/stage115/mmse.csv --tables146 $A/stage146/tables --tables173 $A/stage173/tables --ashs $A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
step() { # NAME PATHS COMMAND...: with what is left of the limit
    local name=$1 paths=$2 t; shift 2; t=$(left); [ "$t" -gt 0 ] || stop "hour limit: the scoring job has used its $LIMIT s"
    PYTHONPATH=$paths timeout -k 20 "$t" python "$@" > "$O/logs/$name.log" 2>&1 && { echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-200); $((used + SECONDS)) s so far"; return 0; }
    [ "$(left)" -gt 0 ] || stop "hour limit: the scoring job has used its $LIMIT s"
    [ "$name" = rest ] && { echo "$(date '+%F %T') rest: stopped early: $(tail -n 1 "$O/logs/rest.log" | cut -c1-200)"; return 0; }
    stop "$name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-300)"
}
if [ ! -e "$O/CODES" ]; then
    step codes "$ENCODE" "$H/encode445.py" codes "$O/codes" --adni "$A"
    echo done > "$O/CODES"
fi
[ -e "$O/out/main.json" ] || step main "$STUDY" "$H/score445.py" main "$O/out" $FLAGS
[ -e "$O/out/second.json" ] || step second "$STUDY" "$H/second445.py" "$O/out/second.json" $FLAGS
table() { step table "$STUDY" "$H/score445.py" table "$O/out"; n=$(cat "$O"/out/*.{json,txt,log} "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}'); [ "$n" = 0 ] || { mkdir -p "$O/held_back"; mv "$O"/out/result.* "$O/held_back/"; stop "an output holds a subject ID"; }; }
table # the verdict is on the disk before any described row
u=$((LAST - used - SECONDS)); [ "$u" -gt 0 ] && step rest "$STUDY" "$H/score445.py" rest "$O/out" --until "$u" $FLAGS
table
echo $((used + SECONDS)) > "$O/seconds_score"; touch "$O/DONE_score"
echo "$(date '+%F %T') JOB DONE score; $((used + SECONDS)) s of graphics card in all"
