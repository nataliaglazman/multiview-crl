#!/bin/bash
# Stage 334's scoring, one CPU job once the six runs are done (rules: causal/stage334/NOTES.md). Reads 15 codes in four processes
# (per-person files, which stay in adni/stage334/parts): H's and Z's twelve and, again, S's three at step 20,000, which gate R compares
# with stage 333's report. The other sixteen reads are copies of stage 333's; the reader checks that each belongs to the same code, people
# and measures. Then the differences, memorisation and agreement, and the report. A pod that starts again goes on from the reads it has.
# Only totals go into adni/stage334/score.json; the job refuses if a file it hands back holds a subject ID. Always exits 0; the last
# line says how it ended. Stage 333's job_score.sh, adapted.
#   bash out/burden_feasibility_20261102/stage334/job_score.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage334 S=$D/stage334/score334.py
L=$O/logs
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage334/score334.py:ab7a027a04a7 stage333/score333.py:811b1462a894 stage330/score330.py:978d393ab05b stage317/plain317.py:86b931499eba \
    stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e stage260/seeds260.py:480c0515735c \
    stage288/score288.py:ad4a01d71ae4 stage222/memorisation.py:ae0cecd5ed06 stage222/seed_stability.py:daf32adad324 stage187/own_parts.py:11daf0021267 \
    stage187/adni_anchors.py:da8b2c4ebbc8 stage187/shared_measures.py:bc51d9a6b49d stage187/width.py:ffd8cc89842d; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export PYTHONPATH=$D/stage334:$D/stage333:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$L" "$O/parts"
echo "$(date '+%F %T') stage 334 scoring on $(hostname)"
threads 16
python -c "import core281, score260, seeds260, score288, score305, plain317, score330, score333, score334, memorisation, seed_stability, own_parts, shared_measures, adni_anchors, width, panel_check
for m, s in ((core281, 281), (score260, 260), (seeds260, 260), (score288, 288), (score305, 305), (plain317, 317), (score330, 330), (score333, 333), (score334, 334), (memorisation, 222),
             (seed_stability, 222), (own_parts, 187), (shared_measures, 187), (adni_anchors, 187), (width, 187)):
    assert f'/stage{s}/' in m.__file__, m.__file__" || stop "a module comes from another stage"
for f in "$A"/stage333/parts/*.pkl; do
    n=$(basename "$f")
    case "$n" in S512at20_*) continue ;; esac
    [ -e "$O/parts/$n" ] || { cp "$f" "$O/parts/$n.copy" && mv "$O/parts/$n.copy" "$O/parts/$n"; }
done
tables=(--anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
threads 4
for i in 0 1 2 3; do python "$S" read "$A" --part "$i/4" "${tables[@]}" > "$L/read$i.log" 2>&1 & done
wait
for i in 0 1 2 3; do grep -q '^READ' "$L/read$i.log" || echo "part $i did not finish: $(tail -n 1 "$L/read$i.log" | cut -c1-160)"; done
echo "$(date '+%F %T') reads done: $(cat "$L"/read?.log | grep -c ': read$') made, $(cat "$L"/read?.log | grep -c ': kept$') kept"
threads 16
python "$S" score "$O/score.json" "$A" "${tables[@]}" > "$L/score.log" 2>&1 && grep -q '^SCORE' "$L/score.log" \
    || stop "score: $(tail -n 1 "$L/score.log" | cut -c1-200)"
grep -E '^(whole|own|against|SCORE)' "$L/score.log" | cut -c1-500
for f in "$O/score.json" "$L"/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE scoring"
