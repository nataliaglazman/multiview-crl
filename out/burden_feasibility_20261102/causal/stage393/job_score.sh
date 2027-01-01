#!/bin/bash
# Left-right pilot, one CPU job after training (RULES.md): the main reading, then what is only described. Group results only. Always exits 0.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102 STAGE=${PILOT_STAGE:-@stage@}
A=$D/adni O=$D/adni/$STAGE H=$D/$STAGE L=$D/adni/$STAGE/logs
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in $STAGE/score_pilot.py:@score_pilot.py@ $STAGE/beside_pilot.py:@beside_pilot.py@ $STAGE/recount393.py:@recount393.py@ $STAGE/RULES.md:@RULES.md@ stage330/score330.py:978d393ab05b stage317/plain317.py:86b931499eba stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f \
    stage260/score260.py:1b4d75bfdf3e stage187/own_parts.py:11daf0021267 stage187/adni_anchors.py:da8b2c4ebbc8 stage187/shared_measures.py:bc51d9a6b49d stage304/quick/bias304.py:@bias304@ stage323/ways323.py:@ways323@; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
MAIN=$H:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
BESIDE=$H:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
echo "$(date '+%F %T') START scoring on $(hostname)"
for x in usual leftright; do for s in 42 1 2; do [ -e "$O/DONE_${x}_s$s" ] || stop "$x seed $s is not finished"; done; done
threads 4
PYTHONPATH=$MAIN python "$H/score_pilot.py" join "$A" "$STAGE" > "$L/join.log" 2>&1 && grep -q '^JOINED' "$L/join.log" || stop "join: $(tail -n 1 "$L/join.log" | cut -c1-200)"
tables=(--anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
for i in 0 1 2 3; do PYTHONPATH=$MAIN python "$H/score_pilot.py" score "$O/score.json" "$A" "$STAGE" --part "$i/4" "${tables[@]}" > "$L/read$i.log" 2>&1 & done
wait
PYTHONPATH=$MAIN python "$H/score_pilot.py" score "$O/score.json" "$A" "$STAGE" "${tables[@]}" > "$L/score.log" 2>&1 && grep -q '^SCORE' "$L/score.log" || stop "score: $(tail -n 1 "$L/score.log" | cut -c1-200)"
PYTHONPATH=$MAIN python "$H/score_pilot.py" rules "$O/score.json" --summary "$O/rule.txt" > "$L/rule.log" 2>&1 || stop "rule: $(tail -n 1 "$L/rule.log" | cut -c1-200)"
PYTHONPATH= python "$H/recount393.py" "$A" "$STAGE" > "$O/recount.txt" 2>&1; grep -q '^RECOUNT AGREES' "$O/recount.txt" || stop "the recount disagrees: $(tail -n 1 "$O/recount.txt" | cut -c1-200)"
threads 2
PYTHONPATH=$BESIDE python "$H/beside_pilot.py" score "$O/beside.json" --adni "$A" --home "$STAGE" "${tables[@]}" --jobs 8 > "$L/beside.log" 2>&1 && grep -q '^BESIDE' "$L/beside.log" || echo "what is only described failed (the main reading stands): $(tail -n 1 "$L/beside.log" | cut -c1-200)"
for f in "$O"/*.json "$O"/*.txt "$O"/curves/*.json "$L"/*.log; do if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi; done
echo "$(date '+%F %T') $(grep -m1 "^PILOT" "$O/rule.txt")"
echo "$(date '+%F %T') JOB DONE scoring"
