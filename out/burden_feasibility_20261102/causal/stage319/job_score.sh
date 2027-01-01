#!/bin/bash
# Stage 319 scoring (rules: causal/stage319/NOTES.md): one CPU job inside Run:ai, after all six runs.
#   bash out/burden_feasibility_20261102/stage319/job_score.sh
# Writes adni/stage319/score.json (totals only) and refuses if any file it wrote holds a subject ID. Always exits 0; its
# last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage319
stop() { echo "$(date '+%F %T') SCORING FAILED: $*"; exit 0; }
for pair in stage319/score319.py:d53c3f518c26 stage251/score251.py:ed7f0c2d2c2e stage187/own_parts.py:11daf0021267 \
    stage187/retrain.py:55e0c082e721 stage187/adni_anchors.py:da8b2c4ebbc8 stage187/shared_measures.py:bc51d9a6b49d \
    stage187/width.py:ffd8cc89842d stage187/code_to_code.py:161ddf192cb7; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONPATH=$D/stage319:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 319 scoring on $(hostname)"
python -c "import score251, retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
for m, s in ((score251, 251), (retrain, 187), (width, 187), (adni_anchors, 187), (own_parts, 187), (shared_measures, 187), (code_to_code, 187)):
    assert f'/stage{s}/' in m.__file__, m.__file__" || stop "a module comes from another stage"
python "$D/stage319/score319.py" score "$O/score.json" --exports "$O/exports" --curves "$O/curves" --visits "$O/visits" \
    --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1 && grep -q '^SCORE' "$O/logs/score.log" \
    || stop "score: $(tail -n 1 "$O/logs/score.log" | cut -c1-200)"
grep -E '^(STEADINESS|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-240
for f in "$O/score.json" "$O"/curves/*.json "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') SCORING DONE"
