#!/bin/bash
# Stage 363, one CPU job (rules: causal/stage363/NOTES.md): is the scanner why p-tau217's place gets unclear in stage 361? A few minutes; a pod
# that starts again begins anew unless the report is there. Only named regions, shares and counts go into adni/stage363/; the job refuses if a file it hands back holds a subject ID. Always
# exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended.
#   bash out/burden_feasibility_20261102/stage363/job_scanner.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage363 S=$D/stage363/scanner363.py KEY=$D/stage320/homes.json
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage363/scanner363.py:86f9da94860a adni/stage361/score.json:7ee0d0025509 stage361/groups361.py:7ea408484fbf stage361/group_regions.py:164f3dff5a57 stage322/graph322.py:6ce140ecf5ff stage320/graph320.py:1e56f5a786cf stage320/homes.json:79fd0faa6c4d \
    stage156/measure_names.json:f77dc4947c20 stage263/score263.py:a3cffc96fee1 stage232/score232.py:430e7be60190 stage226/score226.py:ced84a77793f stage225/score225.py:f23176914239 \
    stage179/score179.py:79819b41b4bd stage156/region_adni.py:b17ff8214bdd stage156/adni_anchors.py:da8b2c4ebbc8 stage156/adni_audit.py:c9dd99300fd3 stage156/code_to_code.py:161ddf192cb7 \
    stage156/crop_gate.py:d4801e5f2af2 stage156/name_content.py:fcbf9d40fcc7 stage156/own_parts.py:11daf0021267 stage156/shared_measures.py:bc51d9a6b49d stage156/more_labels.py:d340517cffae \
    stage156/biomarker_graph.py:b1cf8e46d59c stage156/adni_confounding.py:d63605f56b51 stage156/added_value.py:87aa5e98256d; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$D/stage363:$D/stage361:$D/stage322:$D/stage320:$D/stage263:$D/stage232:$D/stage226:$D/stage225:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 363 on $(hostname)"
L=$O/logs/score_$(cat "$S" "$D/stage361/group_regions.py" "$KEY" | sha256sum | cut -c1-8).log  # one per version of the scorer and the answer key
if ! { grep -qs '^SCORE' "$L" && grep -q '^GATE .*True' "$L" && [ -s "$O/score.json" ]; }; then
    python "$S" score "$O/score.json" "$A" --homes "$KEY" --anchors "$A/stage105/anchors.csv" --manifest "$A/bank_n4_96/manifest.csv" \
        --freesurfer "$A/stage138/freesurfer.csv" --measure-names "$D/stage156/measure_names.json" --jobs 16 > "$L" 2>&1
fi
grep -q '^GATE .*True' "$L" && grep -q '^SCORE' "$L" || stop "score: $(tail -n 1 "$L" | cut -c1-200)"
grep -E '^(PEOPLE|TEST|GROUPS|GATE|SCORE)' "$L" | cut -c1-300
python "$S" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || stop "rules"
for f in "$O/score.json" "$O/rules.txt" "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE"
