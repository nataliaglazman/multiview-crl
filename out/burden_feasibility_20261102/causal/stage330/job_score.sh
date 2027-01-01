#!/bin/bash
# Stage 330, one CPU job once a round's training is done (rules: causal/stage330/NOTES.md). Joins the regional codes
# (per-person files, which stay in adni/stage330), reads them beside the reference codes in four processes, then writes the
# report. A pod that starts again goes on from the reads it has, and a second round keeps the first round's reads. Only
# aggregates go into adni/stage330/score_rROUND.json; the job refuses if a file it hands back holds a subject ID. Always exits 0 (a
# non-zero exit makes Run:ai start the pod again); the last line says how it ended.
#   bash out/burden_feasibility_20261102/stage330/job_score.sh ROUND
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage330 S=$D/stage330/score330.py ROUND=${1:-1}
L=$O/logs/r$ROUND
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case $ROUND in 1 | 2) ;; *) stop "round $ROUND" ;; esac
for pair in stage330/score330.py:978d393ab05b stage317/plain317.py:86b931499eba stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f \
    stage260/score260.py:1b4d75bfdf3e stage288/score288.py:ad4a01d71ae4 stage187/own_parts.py:11daf0021267 \
    stage187/adni_anchors.py:da8b2c4ebbc8 stage187/shared_measures.py:bc51d9a6b49d; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export PYTHONPATH=$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$L"
echo "$(date '+%F %T') stage 330 on $(hostname), round $ROUND"
threads 16
python -c "import core281, score260, score288, score305, plain317, score330, own_parts, shared_measures, adni_anchors, width, panel_check
for m, s in ((core281, 281), (score260, 260), (score288, 288), (score305, 305), (plain317, 317), (score330, 330), (own_parts, 187), (shared_measures, 187), (adni_anchors, 187), (width, 187)):
    assert f'/stage{s}/' in m.__file__, m.__file__" || stop "a module comes from another stage"
python "$S" join "$A" > "$L/join.log" 2>&1 && grep -q '^JOINED' "$L/join.log" || stop "join: $(tail -n 1 "$L/join.log" | cut -c1-200)"
cat "$L/join.log"
tables=(--anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
threads 4
for i in 0 1 2 3; do python "$S" read "$A" --part "$i/4" "${tables[@]}" > "$L/read$i.log" 2>&1 & done
wait
for i in 0 1 2 3; do grep -q '^READ' "$L/read$i.log" || echo "part $i did not finish: $(tail -n 1 "$L/read$i.log" | cut -c1-160)"; done
echo "$(date '+%F %T') reads done"
threads 16
python "$S" score "$O/score_r$ROUND.json" "$A" "${tables[@]}" > "$L/score.log" 2>&1 && grep -q '^SCORE' "$L/score.log" \
    || stop "score: $(tail -n 1 "$L/score.log" | cut -c1-200)"
grep -E '^(whole|own|SCORE)' "$L/score.log" | cut -c1-400
for f in "$O/score_r$ROUND.json" "$L"/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE round $ROUND"
