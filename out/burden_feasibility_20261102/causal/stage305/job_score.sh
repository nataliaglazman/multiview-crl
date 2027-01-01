#!/bin/bash
# Stage 305 scoring, one CPU job after the 48 runs (rules: causal/stage305/NOTES.md). Joins each seed's 16 parcel codes
# (per-person files, which stay in adni/stage305/joined), then reads them beside R_stop, ae512 and stage 256's box code.
# Only aggregates go into adni/stage305/score.json; the job refuses if a file it hands back holds a subject ID. Always
# exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended.
# From 22 Dec 14:00 a pod that starts again keeps what is done: the join, and each code's reads (resume_score305.py).
#   bash out/burden_feasibility_20261102/stage305/job_score.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage305
stop() { echo "$(date '+%F %T') SCORING FAILED: $*"; exit 0; }
for pair in stage305/score305.py:2eef42049537 stage305/resume_score305.py:7b0fb05d71ee stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e \
    stage260/seeds260.py:480c0515735c stage288/score288.py:ad4a01d71ae4; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPATH=$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 305 scoring on $(hostname)"
python -c "import core281, score260, seeds260, score288, memorisation, seed_stability, own_parts, shared_measures, adni_anchors, width
for m, s in ((core281, 281), (score260, 260), (seeds260, 260), (score288, 288), (memorisation, 222), (seed_stability, 222),
             (own_parts, 187), (shared_measures, 187), (adni_anchors, 187), (width, 187)):
    assert f'/stage{s}/' in m.__file__, m.__file__" || stop "a module comes from another stage"
grep -qs '^JOINED' "$O/logs/join.log" || python "$D/stage305/score305.py" join "$A" > "$O/logs/join.log" 2>&1  # its last line
grep -q '^JOINED' "$O/logs/join.log" || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
cat "$O/logs/join.log"
python "$D/stage305/resume_score305.py" score "$O/score.json" "$A" --anchors "$A/stage105/anchors.csv" \
    --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1 \
    && grep -q '^SCORE' "$O/logs/score.log" || stop "score: $(tail -n 1 "$O/logs/score.log" | cut -c1-200)"
grep -E '^(anatomy|memorisation|SCORE)' "$O/logs/score.log" | cut -c1-240
for f in "$O/score.json" "$O/joined.json" "$O"/curves/*.json "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') SCORING DONE"
