#!/bin/bash
# Stage 183 inside one CPU-only Run:ai job (rules in causal/stage183/NOTES.md, written 11 Dec, before any result).
# First the export: stage 131's three 2 mm 20-unit runs and their untrained twins, each one's backbone map over the
# home crops, pooled vector and code, per subject. Then the score, which also reads stage 156's and stage 158's cached
# inputs (read only). Only score.json (aggregates over subjects) is meant to leave the cluster; the per-subject work
# stays in adni/stage183/work.
#   bash out/burden_feasibility_20261102/stage183/job_s183.sh
set -euo pipefail
trap 'echo "$(date "+%F %T") stage 183 FAILED (line $LINENO)"' ERR
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage183
export PYTHONPATH=$D/stage183:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
mkdir -p "$O/logs" "$O/work"
echo "$(date '+%F %T') stage 183 on $(hostname)"
python -c "import where_lost, region_adni, crop_gate, shared_atrophy, adni_anchors, adni_audit, name_content, shared_measures
for m in (where_lost, region_adni, crop_gate, shared_atrophy, adni_anchors, adni_audit, name_content, shared_measures):
    assert m.__file__.endswith('/stage183/' + m.__name__ + '.py'), m.__file__
print('where_lost.py and its pinned modules, from stage183')"
runs=()
for seed in 42 1 2; do runs+=("$A/runs/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed"); done
echo "$(date '+%F %T') the export"
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 python "$D/stage183/where_lost.py" export "$O/work" \
    "${runs[@]}" --exports "$A/stage131/exports" > "$O/logs/export.log" 2>&1
echo "$(date '+%F %T') the score"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$D/stage183/where_lost.py" score "$O/score.json" \
    "$A/stage156/work" "$A/stage158/work" "$O/work" --bank "$A/bank_n4_96" --manifest "$A/bank_n4_96/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --stage150 "$A/stage150" \
    --jobs 16 > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 183 DONE"
