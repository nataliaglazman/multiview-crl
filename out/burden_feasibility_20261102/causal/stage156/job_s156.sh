#!/bin/bash
# Stage 156 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 8 Dec about 09:45 and part D about
# 10:40, before any result). The untrained 2 mm contrastive floors first (adni_anchors.py floor, no training; a
# failure leaves FLOOR out and is said), then region_adni.py score: the measures, both crop sets' features, step A,
# the gates, the codes, step C and part D on ADNI. Only score.json (aggregates over subjects) is meant to leave the
# cluster; the per-subject inputs stay in adni/stage156/work.
#   bash out/burden_feasibility_20261102/stage156/job_s156.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage156
export PYTHONPATH=$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/logs" "$O/floors"
echo "$(date '+%F %T') stage 156 on $(hostname)"
python -c "import region_adni as R, slots, crop_gate, factor_map, region_map, read_map, adni_anchors, shared_measures
import name_content, more_labels, added_value, biomarker_graph, adni_audit, code_to_code
for m in (R, slots, crop_gate, factor_map, region_map, read_map, adni_anchors, shared_measures, name_content,
          more_labels, added_value, biomarker_graph, adni_audit, code_to_code):
    assert m.__file__.endswith('/stage156/' + m.__name__ + '.py'), m.__file__
print('region_adni.py and its pinned modules, from stage156')"
runs=()
for seed in 42 1 2; do runs+=("$A/runs/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed"); done
echo "$(date '+%F %T') the untrained floors"
if ! OMP_NUM_THREADS=16 python "$D/stage156/adni_anchors.py" floor "$O/floors" "${runs[@]}" > "$O/logs/floors.log" 2>&1; then
    echo "$(date '+%F %T') the floors failed (see logs/floors.log): FLOOR is left out"
fi
echo "$(date '+%F %T') the score"
python "$D/stage156/region_adni.py" score "$O/score.json" "$O/work" --exports "$A/stage131/exports" \
    --ae96 "$A/stage144/ae96/trained.npz" --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$O/floors" \
    --stage150 "$A/stage150" --bank "$A/bank_n4_96" --manifest "$A/bank_n4_96/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
    --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables "$A/stage146/tables" \
    --jobs 16 > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 156 DONE"
